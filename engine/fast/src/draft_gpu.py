"""M4-native DFlash2 and DSpark, five draft layers, masked positions and a tree.

Only a hidden-state prefix is imported from MLX. When used in combination
with native.Verifier no proposed IDs are copied to the CPU before verification.
"""
import numpy as np
from metal_graph import metal,bits
from drafter import _TILE,_MERGE,_LATTICE,_EXPAND
import draft_ops as ops

class DraftGraph:
    def __init__(self,v,d,a):
        self.v,self.g,self.d=v,v.g,d
        self.adaptive=None
        self.pack=getattr(a,"draft_layout","raw")
        self.keep_head=bool(getattr(a,"demand",0))
        self.df=bool(d.is_df2)
        self.residual=getattr(a,"draft_residual","rescue")
        # DFlash2 discards the anchor after the final block. DSpark uses
        # that position to predict the first child. For both engines the
        # CLI block includes one root plus (block-1) prediction positions.
        self.width=w=a.block if self.df else a.block-1
        self.positional=bool(getattr(d,"position",None))
        if self.positional and (not self.df or w!=8 or v.m!=8 or not a.pad):
            raise ValueError("The positional adapter needs padded M8 DFlash2")
        self.m=m=v.m
        self.gap=(16 if self.df else 9) if a.pad else w
        if not 2<=a.block<=d.max_n+1 or not 2<=m<=16 or d.group!=32 or d.interleaved:
            raise ValueError("Device drafts require DFlash2 or DSpark Q4_0 with NeoX coordinates")
        if not 2<=a.k<=32 or a.k not in (4,8,16,32) or a.vocab%16 or a.temp<=0:
            raise ValueError("Invalid tree parameters")
        self.freq=v.g.copy((1e6**(-np.arange(64,dtype=np.float64)/64)).astype(np.float32))
        g=v.g
        self.k,self.val=[g.bytes(5*4*v.cap*128*2) for _ in range(2)]
        self.ctx=g.bytes(m*10240*2)
        self.kv=g.bytes(m*5120*2)
        size=max(w,m)
        self.h,self.x,self.y,self.xp,self.q,self.z=[g.bytes(size*2048*2) for _ in range(6)]
        self.dyn=g.bytes(w*512*2)
        self.qkv=g.bytes(w*3072*2)
        self.gu=g.bytes(w*12288*2)
        self.ff=g.bytes(w*6144*2)
        self.best=g.bytes((a.block-1)*a.vocab*2)
        self.hp=g.bytes((a.block-1)*256*2)
        self.parents=g.bytes(m*4)
        self.parents_cpu=g.view(self.parents,np.int32)
        self.mixer=None
        self.rank_adapter=None
        if getattr(d,"adapter",None) is not None:
            if not self.df or w!=8 or m!=8 or not a.pad:
                raise ValueError("The rank correction requires padded M8 DFlash2")
            from draft_rank import Adapter
            self.rank_adapter=Adapter(self.g,d.adapter)
        if getattr(d,"mixer",None) is not None:
            from draft_mix import Mixer
            self.mixer=Mixer(self,d,a)
        self.plan(a)
        if self.rank_adapter and self.rank_adapter.n!=11:raise ValueError("Incomplete rank correction")
        if self.mixer and self.mixer.slot!=10:raise ValueError("Incomplete residual path")
        if self.positional:
            from draft_slots import wire
            wire(self.g,d)
        self.d=None
    def mm(self,w,x,y,m):
        n,k=w[0].shape[0],w[0].shape[1]*8
        group=k//w[1].shape[1]
        assert group in (32,64) and k%128==0 and n%16==0
        g=self.g
        kind=self.pack
        if kind=="tile" or kind.startswith("glu"):kind="i32x4" if group==64 else "p8x4"
        if kind!="raw" and not (w is self.d.head and self.keep_head):
            from draft_packed import add
            return add(g,w,x,y,m,kind)
        bn=16
        sp=4
        s=g.copy(w[1])
        b=g.copy(w[2]) if group==64 else s
        name=f"d_{n}_{k}_{m}_{group}"
        code=g.copy(w[0])
        if w is self.d.head:self.weight_slots=[code,s,b]
        g.add(name,"half X,uint W,half S,half B,half* Y",metal("draft4"),
              [x,code,s,b,y],n//bn*sp*32,sp*32,M=m,N=n,K=k,SP=sp,BN=bn,G=group,AFFINE=group==64)
    def norm(self,norm,m,base=None):
        g=self.g
        if base is not None and self.mixer:
            return self.mixer.pair(self,norm,base)
        norm_body=ops.NORM
        if not self.df:
            norm_body=norm_body[:norm_body.index("    half4 prev=")]+"    a+=x;\n"+norm_body[norm_body.index("    *(device half4*)(H+"):]
        if base is not None and self.df and self.residual!="legacy":
            norm_body=ops.RESCUE
        g.add("dres" if base is not None else "dnorm",
              "half* H,half Y,half DYN,half BASE,half NORM,half* X",norm_body,
              [self.h,self.y,self.dyn,base if base is not None else self.dyn,g.copy(norm),self.x],
              m*512,512,RES=base is not None,WIDE=self.residual=="wide")
    def dynamic(self,l,tag):
        if self.rank_adapter:self.rank_adapter.add(self.x)
        self.mm(l[tag+"_dynamic"],self.x,self.dyn,self.width)
        if self.positional:
            i=next(i for i,layer in enumerate(self.d.layers) if layer is l)
            base=self.g.copy(self.d.position[f"slot_{i}_{tag}_base"])
        else:base=self.g.copy(l[tag+"_base"])
        self.g.add("dpre","half X,half DYN,half BASE,half* Y",ops.PRE,
                   [self.x,self.dyn,base,self.xp],self.width*512,128)
        return base
    def qk(self,i=None,l=None):
        g,v,d=self.g,self.v,self.d
        c=i is None
        k=self.k if c else (self.k,i*4*v.cap*128*2)
        val=self.val if c else (self.val,i*4*v.cap*128*2)
        wk=g.copy(d.knorm if c else l["kn"])
        wq=wk if c else g.copy(l["qn"])
        g.add("dkv" if c else "dqkv",
              "uint CTL,half Y,half WQ,half WK,float FREQ,half* Q,half* KEY,half* VALUE",ops.POSITIONS,
              [v.ctl,self.kv if c else self.qkv,wq,wk,self.freq,self.q,k,val],
              (self.m if c else self.gap)*20*32,128,CAP=v.cap,WIDTH=self.width,CONTEXT=c)
        if c:return
        # Bidirectional attention over context and all (possibly synthetic)
        # masks. Preserve only the requested query rows.
        code=metal("gqa2")
        code=code[:code.index("const uint prefix")] + """
const uint prefix=CTL[0];
const uint logical_len=prefix+BLOCK;
const uint lo=0;
""" + code[code.index("const uint query_index"):]
        code=code.replace("vec<T, 4>","half4").replace("device T*","device half*")
        code=code[:code.index("const uint next_slot")]+"""
for(uint src=sg;src<logical_len;src+=32){
"""+code[code.index("    const float4 key"):]
        for kv in ("K","V"):
            code=code.replace(kv+"cache_strides[1]","(CAP*128)").replace(kv+"cache_strides[2]","128")
        code=code[:code.index("        const T logit")] + """
        *((device B4*)(Y+(query_index+j)*128+4*sg))=B4(numer/denom);
    }
}
"""
        g.add("datt","uint CTL,half Q,half Kcache,half Vcache,half* Y",code,[v.ctl,self.q,k,val,self.z],
              1024,1024,self.width*8,CAP=v.cap,BLOCK=self.gap)
    def plan(self,a):
        v,g,d=self.v,self.g,self.d
        w=self.width;m=self.m
        self.history=None
        if getattr(a,"reuse",0):
            if not a.cycles or not 1<=a.ngram<=32:
                raise ValueError("Request suffix scoring needs GPU cycles and n-gram 1..32")
            self.history=g.bytes(v.cap*4)
            self.history_cpu=g.view(self.history,np.uint32)
        g.mark("draft_ctx")
        self.blend=None
        if getattr(a,"blend",None):
            from hidden_blend import HiddenBlend
            self.blend=HiddenBlend(self,a)
        g.add("dtaps","uint CTL,T F,half* X",ops.TAPS,[v.ctl,v.tapbuf,self.ctx],m*2560,128)
        self.mm(d.fc,self.ctx,self.h,m)
        self.norm(d.hnorm,m)
        self.mm(d.ctxkv,self.x,self.kv,m)
        self.qk()
        g.mark("draft_block")
        if v.packed_head is not None:
            if v.af:
                import affine_code
                compact_embedding=lambda draft,split:affine_code.embedding(draft,v.head_left)
            elif v.head_table:
                import affine_table
                compact_embedding=lambda draft,split:affine_table.embedding(draft,v.head_left)
            elif v.head_left:from compact_left import compact_embedding
            else:from native_ops import compact_embedding
            g.add("dtokens","uint CTL,uint P,half* H",compact_embedding(True,split=bool(v.screen)),
                  [v.ctl,v.packed_head,self.h],w*512,128,STREAM=v.head_stream)
        else:
            g.add("dtokens","uint CTL,uint W,T S,T B,half* H",ops.TOKENS,
                  [v.ctl]+v.weight(v.t.head)+[self.h],w*512,128)
        self.norm(d.layers[0]["an"],w)
        for i,l in enumerate(d.layers):
            g.mark(f"draft_{i}")
            base=self.dynamic(l,"attn") if self.df else self.dyn
            self.mm(l['qkv'],self.xp if self.df else self.x,self.qkv,w)
            self.qk(i,l)
            if getattr(d,"local_value",None) is not None:
                if not self.df or self.width!=8 or self.m!=8 or not a.pad:
                    raise ValueError("Local value path requires padded M8 DFlash2")
                from draft_local import add as add_local
                add_local(g,v.ctl,(self.val,i*4*v.cap*128*2),self.z,d.local_value[i],v.cap)
            self.mm(l["o"],self.z,self.y,w)
            self.norm(l["fn"],w,base)
            base=self.dynamic(l,"ffn") if self.df else self.dyn
            if self.pack in ("glu1","glu2","glu3","glu4") and w==8:
                from draft_fusion import add
                add(g,l["gu"],self.xp if self.df else self.x,self.ff,int(self.pack[-1]))
            else:
                self.mm(l["gu"],self.xp if self.df else self.x,self.gu,w)
                g.add("dswi","half GU,half* FF",ops.GATED,[self.gu,self.ff],w*1536,128)
            self.mm(l["down"],self.ff,self.y,w)
            self.norm(d.layers[i+1]["an"] if i<4 else d.norm,w,base)
        if self.rank_adapter:self.rank_adapter.add(self.x)
        g.mark("draft_head")
        n=a.block-1
        head_in=(self.x,2048*2) if self.df else self.x
        if self.blend:head_in=self.blend.input(self)
        self.mm(d.head,head_in,self.best,n)
        if self.df:self.mm(d.sel,(self.x,2048*2),self.hp,n)
        g.mark("draft_tree")
        k=a.k;nc=a.vocab
        lists=g.bytes(n*32*k*4)
        words=g.bytes(n*k*4)
        unary=g.bytes(n*k*4)
        mass=g.bytes(n*4)
        logp=g.bytes(n*k*k*4)
        temp=g.copy(np.array([a.temp,a.correction,a.mass],np.float32))
        tile,merge=(_TILE,_MERGE) if self.residual=="legacy" else ops.safe_selection(_TILE,_MERGE)
        g.add("dtop","half X,uint* Lists",tile,[self.best,lists],8192,256,n,Q=k,V=nc,C=(nc+8191)//8192)
        ids_slot=g.copy(d.ids)
        if getattr(a,"demand",0):
            from vocab import DemandVocab
            self.adaptive=DemandVocab(self,self.weight_slots,ids_slot,v.weight(v.t.head),a.demand)
        g.add("dmerge","half X,uint Lists,int Ids,int* Words,float* Unary,float* Mass",merge,
              [self.best,lists,ids_slot,words,unary,mass],256,256,n,Q=k,V=nc)
        code=_LATTICE.replace("(corr + Unary","(Temp[1]*corr + Unary").replace("+ Mass[row]","+ Temp[2]*Mass[row]")
        extra="";arg=[]
        if self.history is not None:
            hint=g.bytes(n*8)
            boost=g.copy(np.array([a.reuse*a.temp],np.float32))
            self.boost_cpu=g.view(boost,np.float32)
            g.add("reuse","uint CTL,uint History,float Boost,uint2* Hint",metal("reuse"),
                  [v.ctl,self.history,boost,hint],256,256,N=n,MINLEN=a.ngram)
            code=code.replace("float corr = simd_sum(sum);","""float corr = simd_sum(sum);
float boost = (word==Hint[row].x && (row==0 || prev==Hint[row-1].x))?
    as_type<float>(Hint[row].y) : 0.0f;
""").replace("+ Unary[row * Q + sg]", "+ Unary[row * Q + sg] + boost")
            extra=",uint2 Hint";arg.append(hint)
        if self.residual!="legacy":
            code=code.replace("float corr = simd_sum(sum);","float corr = simd_sum(sum); if(!isfinite(corr)) corr=0.f;")
        state=None
        gain=getattr(a,"word_strength",1.)
        if getattr(a,"word_state",None) and gain!=0.:
            if (m,k,n,self.df)!=(8,16,7,True) or getattr(d,"lags",None) is not None:
                raise ValueError("The word state requires a plain 7 x 16 DFlash2 lattice")
            from word_state import read,lattice
            state=read(a.word_state,getattr(a,"draft_calibration",None))
            code,more,slots=lattice(g,code,state[0],gain)
            extra+=more
            arg.extend(slots)
        g.add("dlattice","int Words,float Unary,float Mass,int Anchor,half Pred,half Succ,half Hp,float Temp,float* LogP"+extra,
              code,[words,unary,mass,(v.ctl,12),g.copy(d.pred),g.copy(d.succ),self.hp,temp,logp]+arg,
              32*k*k,32*k,n,Q=k,DYNAMIC=self.df)
        code=_EXPAND[:_EXPAND.index("if (lane <= N)")] + ops.MAP
        code=code.replace("Anchor[0]","int(CTL[3])")
        extra="";extra_slots=[]
        if state:
            from word_state import plan
            code,extra,extra_slots=plan(g,code,state,(self.x,2048*2),gain,a.temp)
        if getattr(d,"lags",None) is not None and getattr(a,"lag_strength",1.)!=0.:
            if m!=8 or k!=16 or n!=7 or not self.df:raise ValueError("Expected DFlash2 8x16")
            from prefix_lattice import plan
            code,extra,extra_slots=plan(g,d.lags*getattr(a,"lag_strength",1.),code)
        g.add("dexpand","int Words,uint CTL,float LogP,uint* Tokens,int* Parents,uint* Pos,uint* A,uint* P"+extra,
              code,[words,v.ctl,logp,v.ids,self.parents,v.pos,v.paths,v.hist]+extra_slots,32,32,Q=k,N=m-1,M=n)
    def reset(self,d,taps):
        if self.blend:self.blend.reset()
        s=d.new_state()
        d.commit(s,taps)
        import mlx.core as mx
        mx.eval(s.keys,s.values)
        for buf,x in ((self.k,s.keys),(self.val,s.values)):
            n=x.shape[2]
            self.g.view(buf,np.float16,(5,4,self.v.cap,128))[:,:,s.offset-n:s.offset]=bits(x)
