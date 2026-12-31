"""Fixed-geometry LFM3-1.7B verifier for Apple GPU family 9."""
import os, time
from time import perf_counter as clock
import numpy as np
import mlx.core as mx
from metal_graph import Graph,metal,bits
from engine import Target,prefill,frequencies,greedy
from drafter import TAPS,DSpark,DFlash2,greedy_path
from lookup import Lookup,ToolGrammar
import native_ops as op

class Verifier:
    def __init__(self,lm,m=8,mode="quad_sum",capacity=4096,dual=True,draft=None,compact=False,indirect=False,screen=None,hint=0,placement=0,fuse_sandwich=0,share=None,audit_share=False,metadata=None,tied=False):
        if not 1<=m<=16:raise ValueError("M must be 1..16")
        self.silu=0
        self.triple=(0,0)
        if mode.startswith("triple"):
            # First code for the 7680 -> 2048 down projection. The second
            # selects the 2048 -> 2048 projection after attention/conv.
            codes=tuple(map(int,mode[len("triple"):].split("_")))
            if len(codes)==1:codes=codes*2
            if m!=8 or len(codes)!=2 or any(i and not 24<=i<=33 for i in codes):
                raise ValueError("Expected triple25 or triple25_0 with M=8")
            self.triple=codes
            mode="envelope2"
        if mode.startswith("silu"):
            self.silu=int(mode[4:])
            if self.silu not in range(1,10) or m!=8:raise ValueError("Expected silu1..silu9 and M=8")
            mode="envelope2"
        if mode not in ("quad_sum","quad","strict","burst1","burst6","burst5","envelope","envelope2","pair12","dict2","dict4","blend2","duet5","duet6","duet4") and not mode.startswith(("guard","center","packed","fold","scaled","stream","hybrid","panel","af16")):
            raise ValueError("Choose quad_sum, quad or guard4")
        self.m=m
        self.mode=mode
        self.shared_bytes=0
        self.share=share
        self.audit_share=audit_share
        if share and (mode!="envelope2" or not compact or self.silu or screen or placement):
            raise ValueError("Single-copy weights need a compact shared envelope2 or triple graph")
        self.cap=cap=capacity+16
        self.dual=dual
        self.pack_mode=mode.startswith(("packed","center","scaled"))
        self.t=Target(lm,"guard"+mode[6:].lstrip("w") if self.pack_mode else mode,
                      stream_weights=compact and mode.startswith(("burst","foldz","envelope","pair12","dict","blend","duet","af16")))
        self.g=g=Graph(indirect,hint=hint,placement=placement)
        g.meta_pack=(getattr(draft[1],"meta_pack",None) if draft is not None else None) or "python"
        self.ctl=g.bytes((10+m)*4)
        self.ids=g.bytes(m*4)
        self.paths=g.bytes(m*(1+m)*4)
        self.hist=g.bytes(m*7*4)
        self.pos=g.bytes(m*4)
        self.inputs=g.view(self.ids,np.uint32)
        self.controls=g.view(self.ctl,np.uint32)
        self.anc=g.view(self.paths,np.uint32,(m,m+1))
        self.anc7=g.view(self.hist,np.uint32,(m,7))
        self.positions=g.view(self.pos,np.uint32)
        self.conv=g.bytes(13*(6+m)*2048*2)
        self.kc,self.vc=(g.bytes(11*4*cap*128*2) for _ in range(2))
        self.proj=g.bytes(m*6144*2)
        self.h,self.x,self.out,self.q,self.z=(g.bytes(m*2048*2) for _ in range(5))
        self.gate=g.bytes(m*16*2)
        self.act=g.bytes(m*15360*2)
        self.ff=g.bytes(m*7680*2)
        self.xr=g.bytes(m*4)
        self.sums=g.bytes(m*7680//16*4)
        self.logits=g.bytes(m*128000*2)
        self.tapbuf=g.bytes(m*5*2048*2)
        self.top,self.high=(g.bytes(m*4) for _ in range(2))
        self.answers=g.view(self.top,np.uint32)
        self.maxima=g.view(self.high,np.float32)
        self.features=g.view(self.tapbuf,np.uint16,(m,10240))
        self.kinds=[]
        self.weights={}
        self.packed_head=None
        self.compact=compact
        self.head_stream=mode=="hybrid" or mode.startswith("stream")
        self.head_table=mode.startswith("dict") and not screen
        self.head_left=(mode in ("envelope2","dict4") or mode.startswith("duet")) and not screen
        self.af=int(mode[4:]) if mode.startswith("af16") else 0
        if self.af:
            if self.af not in range(1,7) or screen:raise ValueError("Invalid affine specialization")
            self.head_left=self.af>3
        self.screen=screen
        if screen:
            if m!=8 or screen not in ("t16x4","t16x8","t32x4","t32x8","f16x8"):
                raise ValueError("The screened target head requires eight rows and a known layout")
            from slice3 import pack
            self.packed_head=g.copy(pack(self.t.head))
        elif compact and (self.af or self.head_stream or mode.startswith(("foldz","panel","burst","envelope","pair12","dict","blend","duet"))):
            if self.af:
                import affine_code
                w,c,zero=affine_code.pack(self.t.head,left=self.head_left)
                if not c or zero:raise ValueError("Unexpected head quantization")
                self.packed_head=g.copy(w)
            elif self.head_table:
                import affine_table
                self.packed_head=g.copy(affine_table.pack(self.t.head,variant=int(mode[-1]),check=True))
            elif self.head_left:
                from transpose_graph import transpose_pack
                self.packed_head=g.copy(transpose_pack(*self.t.head,gated=False,stream=True))
            elif self.head_stream:
                from stream_graph import stream_pack
                self.packed_head=g.copy(stream_pack(*self.t.head))
            else:
                from fold import fold_pack
                self.packed_head=g.copy(fold_pack(*self.t.head,planar=True))
        self.device=self.advance=None
        if metadata and "@" in metadata:
            if (self.mode!="envelope2" or self.m!=8 or not compact or self.screen
                    or placement or self.silu or fuse_sandwich):
                raise ValueError("Shared W13 requires compact envelope2 or triple, without sandwich fusion")
            from shared17 import configure
            metadata=configure(g,metadata)
        self.construct(draft)
        if tied:
            if not (share=="all" and self.head_left and mode=="envelope2"):
                raise ValueError("Sharing the tied vocabulary requires --shared-weights all and envelope2 or triple")
            from tied import attach as share_table
            self.shared_bytes+=share_table(g,self.packed_head,lm.model,audit=audit_share)
        # Keep the native graph lifetime independent of Python's cycle GC.
        if self.device is not None:
            import weakref
            self.device.v=weakref.proxy(self)
            if self.advance is not None:self.advance.v=weakref.proxy(self)
        self.fused_count=0
        if fuse_sandwich:
            from fuse_sandwich import fuse
            self.fused_count=fuse(g,fuse_sandwich)
        if self.screen and draft is not None and getattr(draft[1],"slots",0):
            # Topic ranking can use coarse logits. The final target winner
            # still uses the exact verification head.
            entries=[b for name,_,_,_,b in g.launches if name=="topic_rank"]
            if len(entries)!=1 or g.sizes[self.coarse]!=m*128000*4:
                raise ValueError("Incompatible target head for shortlist")
            entries[0][1]=self.coarse
        self.metadata=None
        if metadata:
            if self.mode!="envelope2" or self.screen or placement or self.silu:
                raise ValueError("Metadata compression needs envelope2 or triple")
            from mul16 import specialize
            self.metadata=specialize(g,metadata)
            if hasattr(g,"bank17"):
                g.bank17.describe(self.metadata)
        if draft is not None and getattr(draft[1],"head_bound",None):
            if not self.head_left or not self.advance or getattr(draft[1],"audit_logits",False):
                raise ValueError("Bounded search needs x2, device cycles and greedy-only scores")
            from bounds_head import install as bounded
            bounded(g,draft[1].head_bound,getattr(draft[1],"head_bound_audit",False))
        if draft is not None and getattr(draft[1],"attn_layout",None):
            from stripe_attn import replace as specialise_attention
            specialise_attention(g,draft[1].attn_layout,m,cap,draft[1])
        g.compile()
        self.t=None
        mx.clear_cache()
    def weight(self,w):
        if id(w) not in self.weights:
            self.weights[id(w)]=[self.g.copy(x) for x in w]
        return self.weights[id(w)]
    def mm(self,w,x,y,gated=False):
        g=self.g
        n,k=w[0].shape[0],w[0].shape[1]*8
        m=self.m
        name=f"q_{n}_{k}"
        packed=self.packed_head if w is self.t.head else None
        if gated and hasattr(g,"bank17"):
            from shared17 import add as add_w13
            return add_w13(self,w,x,y)
        if n==2048 and not gated and self.triple[int(k==2048)]:
            from triple_graph import add_triple
            return add_triple(self,w,x,y,variant=self.triple[int(k==2048)])
        if self.silu and gated:
            from silu_graph import add_silu
            return add_silu(self,w,x,y,gated=True,variant=self.silu)
        if self.af:
            from affine_code import add
            return add(self,w,x,y,gated,variant=self.af,packed=(packed,True,False) if packed is not None else None)
        if self.screen and w is self.t.head:
            from slice_fast import add
            bn,sp=map(int,self.screen[1:].split("x"))
            small=self.screen.startswith("t")
            self.coarse,self.radius,self.lower=add(g,w,packed,x,y,m,bn,sp,"screen",half=small,tight=small)
            return
        if self.mode.startswith("panel"):
            from panel_graph import add_panel
            return add_panel(self,w,x,y,gated,variant=int(self.mode[5]),packed=packed)
        if self.mode.startswith("duet"):
            from duet_graph import add_duet
            return add_duet(self,w,x,y,gated,variant=int(self.mode[-1]),packed=packed,narrow=True)
        if self.mode.startswith(("dict","blend")):
            if self.mode=="blend2" and (gated or w is self.t.head):
                from burst_graph import add_burst
                return add_burst(self,w,x,y,gated,variant=6,packed=packed)
            import affine_table
            v=4 if self.mode=="dict4" and w is self.t.head else 2
            return affine_table.add(self,w,x,y,gated,variant=v,packed=packed,check=True)
        if self.mode.startswith(("envelope","pair12")):
            from burst_graph import add_burst
            if w is self.t.head:
                if self.head_left:
                    return add_burst(self,w,x,y,variant=2,packed=packed)
                from fold_ftz_graph import add_ftz
                return add_ftz(self,w,x,y,mode=1,planar=True,packed=packed)
            if self.mode=="pair12" and (gated or n!=2048):
                return add_burst(self,w,x,y,gated,variant=6)
            return add_burst(self,w,x,y,gated,variant=1,envelope=True)
        if self.mode.startswith("burst"):
            if w is self.t.head:
                from fold_ftz_graph import add_ftz
                return add_ftz(self,w,x,y,mode=1,planar=True,packed=packed)
            if gated and self.mode=="burst5":
                from half_fold import add_half
                return add_half(self,w,x,y,gated,variant=5)
            from burst_graph import add_burst
            return add_burst(self,w,x,y,gated,variant=1 if gated and self.mode=="burst1" else 6)
        if self.mode=="hybrid":
            # Select the best verified shape from stream_repeat, no dispatch-time branch.
            if gated or (n==2048 and k==2048):
                from fold_ftz_graph import add_ftz
                return add_ftz(self,w,x,y,gated,mode=1,planar=True)
            from stream_graph import add_stream
            return add_stream(self,w,x,y,gated,variant=4 if n==128000 else 1,packed=packed)
        if self.mode.startswith("stream"):
            from stream_graph import add_stream
            return add_stream(self,w,x,y,gated,variant=int(self.mode[6]),packed=packed)
        if self.mode.startswith("foldz"):
            from fold_ftz_graph import add_ftz
            return add_ftz(self,w,x,y,gated,mode=int(self.mode[5]),planar=True,packed=packed)
        if self.mode.startswith("fold"):
            from fold_graph import add_fold
            return add_fold(self,w,x,y,gated,mode=int(self.mode[5]),planar=self.mode[4]=="p",bf16=self.mode.endswith("b"))
        if self.pack_mode:
            import qmetal
            bn=32 if "w" in self.mode else 16
            if n%bn:bn=16
            sp=8 if bn==32 and k>2048 else 4
            g.add("sigma_"+str(k),"T X,float* XR,float* XS",metal("gsums"),[x,self.xr,self.sums],m*256,256,K=k)
            wn=g.copy(self.t.norms[id(w)])
            packed=g.copy(qmetal.pack(*w))
            g.add(name,"T X,uint P,float WN,float XR,float XS,T* Y,float* RAW",metal("packed_guard"),
                  [x,packed,wn,self.xr,self.sums,self.act if gated else y,self.high],
                  n//bn*sp*32,sp*32,M=m,N=n,K=k,SP=sp,BN=bn,BAND=self.t.band,REPLAY=True,REPORT=False,
                  CENTER=self.mode.startswith(("center","scaled")),SCALED=self.mode.startswith("scaled"))
            if gated:g.add("swiglu","T A,T* Y",op.SWIGLU,[self.act,y],m*7680,256)
            return
        params=[x]+self.weight(w)
        if self.t.guard:
            bn,sp=16,4
            g.add("sigma_"+str(k),"T X,float* XR",op.RMS,[x,self.xr],m*256,256,K=k)
            wn=g.copy(self.t.norms[id(w)])
            g.add(name,"T X,uint W,T S,T B,float WN,float XR,T* Y,float* RAW",metal("guarded"),
                  params+[wn,self.xr,self.act if gated else y,self.sums],
                  n//bn*sp*32,sp*32,M=m,N=n,K=k,SP=sp,BN=bn,BAND=self.t.band,REPLAY=True,REPORT=False)
            if gated:
                g.add("swiglu","T A,T* Y",op.SWIGLU,[self.act,y],m*7680,256)
        else:
            pre=self.mode!="quad"
            if pre:
                g.add("sums","T X,float* TOTALS",metal("sums"),[x,self.sums],m*k//16,32)
            g.add(name,"T X,uint W,T S,T B,float TOTALS,T* Y",metal("quad"),
                  params+[self.sums,y],n//4*32,64,M=m,K=k,N=n,PRE=pre,GATED=gated)
    def residual(self,post,nxt,tap=-1):
        code=metal("sandwich")
        code=code.replace("HOUT + start","H + start")
        if tap>=0:
            code=code.replace("= a;\n    } else {","= a;\n        *((device B4*)(TAPS+threadgroup_position_in_grid.x*10240+4*t))=a;\n    } else {")
        self.g.add("residual_tap" if tap>=0 else "residual",
                   "T O,T* H,T POST,T NEXT,T* X,T* TAPS",code,
                   [self.out,self.h,self.g.copy(post),self.g.copy(nxt),self.x,(self.tapbuf,max(tap,0)*4096)],
                   self.m*512,512)
    def attention(self,a,sw,idx):
        g=self.g;m=self.m
        key=(self.kc,idx*4*self.cap*128*2)
        val=(self.vc,idx*4*self.cap*128*2)
        name="sw" if sw else "fa"
        code=metal("qkpack").split("} else {\n    // (head, sequence)")[0]+"}\n"
        code=code.replace("uint(OLDK_shape[2])","CTL[0]").replace("prev + M","CAP")
        freq=g.copy(a.rope._freqs.astype(mx.float32)) if not sw else self.xr
        g.add("prepare_"+name,"T PROJ,T WQ,T WK,uint CTL,uint POS,float FREQ,T* Q,T* KC,T* VC,T* GATE",
              code,[self.proj,g.copy(a.q_norm.weight),g.copy(a.k_norm.weight),self.ctl,self.pos,freq,self.q,key,val,self.gate],
              m*20*32,128,M=m,SW=sw,OFFSETS=True,CAP=self.cap)
        code=metal("gqa2" if self.dual else "attention").replace("uint(Kcache_shape[2]) - M","CTL[0]").replace("SLOT[0]","CTL[1]")
        for kv in ("K","V"):
            code=code.replace(kv+"cache_strides[1]","(CAP*128)").replace(kv+"cache_strides[2]","128")
        g.add("attention_"+name,"T Q,T Kcache,T Vcache,T GATE,uint PATH,uint CTL,T* Y",code,
              [self.q,key,val,self.gate,self.paths,self.ctl,self.z],1024,1024,m*(8 if self.dual else 16),
              M=m,WINDOW=sw,RING=sw,TREE=True,CAP=self.cap)
    def construct(self,draft=None):
        t=self.t;g=self.g;m=self.m
        g.mark("commit")
        g.add("commit_state","uint CTL,T* CONV,T* KC,T* VC",op.COMMIT,[self.ctl,self.conv,self.kc,self.vc],
              13*512+44*32,128,M=m,CAP=self.cap)
        if draft is not None:
            if getattr(draft[1],"slots",0):
                from topic import TopicGraph as DraftGraph
            else:
                from draft_gpu import DraftGraph
            if getattr(draft[1],"peer",0):
                from peer_vote import voted
                DraftGraph=voted(DraftGraph)
            self.device=DraftGraph(self,*draft)
            if getattr(draft[1],"guide",None) in ("chain","records","series"):
                if m!=8 or not getattr(draft[1],"cycles",0) or getattr(draft[1],"elastic",None):
                    raise ValueError("Chain guidance requires fixed M8 autonomous execution")
                # A bounded proposal window and an absolute starting position.
                # Slot 0 is always the last true target word, even on mismatch.
                self.chain_buf=g.bytes((2+128)*4)
                self.chain_cpu=g.view(self.chain_buf,np.uint32)
                self.chain_cpu.fill(0)
                g.mark("chain")
                g.add("chain_candidate","uint CTL,uint Guess,uint* Tokens,int* Parents,uint* Pos,uint* A,uint* P",
                      metal("chain"),[self.ctl,self.chain_buf,self.ids,self.device.parents,self.pos,self.paths,self.hist],32,32)
            if self.compact:
                mx.synchronize()
                mx.clear_cache()
        g.mark("embed")
        pre=g.copy(t.model.layers[0].operator_norm.weight)
        if self.packed_head is not None:
            if self.af:
                import affine_code
                compact_embedding=lambda split:affine_code.embedding(left=self.head_left)
            elif self.head_table:
                import affine_table
                compact_embedding=lambda split:affine_table.embedding(left=self.head_left)
            elif self.head_left:from compact_left import compact_embedding
            else:compact_embedding=op.compact_embedding
            g.add("embed","uint IDS,uint P,T PRE,T* H,T* X",compact_embedding(split=bool(self.screen)),
                  [self.ids,self.packed_head,pre,self.h,self.x],m*512,512,STREAM=self.head_stream)
        else:
            g.add("embed","uint IDS,uint W,T S,T B,T PRE,T* H,T* X",op.EMBED,
                  [self.ids]+self.weight(t.head)+[pre,self.h,self.x],m*512,512)
        ca=cc=0
        for i,(layer,ws) in enumerate(zip(t.model.layers,t.p)):
            g.mark(f"{i}_w0")
            self.mm(ws[0],self.x,self.proj)
            g.mark(f"{i}_operator")
            if layer.is_attention_layer:
                self.kinds.append(("att",ca))
                self.attention(layer.self_attn,layer.layer_type=="sliding_attention",ca)
                ca+=1
            else:
                self.kinds.append(("conv",cc))
                code=metal("tree7")
                code=code[:code.index("if (row == 0)")] + code[code.index("float acc ="):]
                code=code.replace("HIST[","STATES[")
                g.add("tree7","T BCX,T W,T* STATES,uint PATH,T* Y",code,
                      [self.proj,g.copy(layer.conv.conv.weight),(self.conv,cc*(6+m)*4096),self.hist,self.z],
                      2048,128,m,M=m,C=2048)
                cc+=1
            g.mark(f"{i}_w1")
            self.mm(ws[1],self.z,self.out)
            g.mark(f"{i}_res1")
            self.residual(layer.post_operator_norm.weight,layer.ffn_norm.weight)
            g.mark(f"{i}_w13")
            self.mm(ws[2],self.x,self.ff,True)
            g.mark(f"{i}_w2")
            self.mm(ws[3],self.ff,self.out)
            g.mark(f"{i}_res2")
            nxt=t.model.layers[i+1].operator_norm if i<23 else t.model.embedding_norm
            self.residual(layer.post_ffn_norm.weight,nxt.weight,TAPS.index(i) if i in TAPS else -1)
            if self.share:
                from shared_weights import attach
                self.shared_bytes+=attach(g,i,layer,self.share,self.audit_share)
        assert ca==11 and cc==13
        g.mark("lm_head")
        self.mm(t.head,self.x,self.logits)
        g.mark("argmax")
        g.add("maximum","T A,uint* OUT,float* HIGH",op.MAXIMUM,[self.logits,self.top,self.high],m*512,512)
        if self.device and getattr(draft[1],"cycles",0):
            from advance import Advance
            self.advance=Advance(self,draft[1])
    def reset(self,ctx,pos,origin=None):
        if pos+self.m>self.cap:raise ValueError("Context exceeds allocation")
        self.origin=getattr(ctx,"origin",max(0,pos-257)) if origin is None else origin
        c=self.g.view(self.conv,np.uint16,(13,6+self.m,2048))
        k,v=[self.g.view(i,np.uint16,(11,4,self.cap,128)) for i in (self.kc,self.vc)]
        mx.eval(ctx)
        for (kind,i),state in zip(self.kinds,ctx,strict=True):
            if kind=="conv":c[i,:6]=bits(state)[0]
            else:
                for buf,x in zip((k,v),state):
                    n=x.shape[2]
                    buf[i,:,pos-n:pos,:]=bits(x)[0]
    def set(self,tokens,parents,pos,prev):
        m=self.m
        if pos+m>self.cap or len(tokens)!=m or len(parents)!=m or parents[0]!=-1:
            raise ValueError("Invalid prefix or verification tree")
        self.prepare(tokens[0],pos,prev)
        self.inputs[:]=tokens
        self.set_paths(parents,pos)
    def prepare(self,root,pos,prev):
        self.controls[:4]=[pos,(pos-self.origin)%256,len(prev),root]
        if prev:
            self.controls[4:10]=(list(range(6))+[6+i for i in prev])[-6:]
            self.controls[10:10+len(prev)]=prev
    def set_paths(self,parents,pos):
        paths=[]
        for i,p in enumerate(parents):
            if i and not 0<=p<i:raise ValueError("Tree must be in topological order")
            path=(paths[p] if i else [])+[i]
            paths.append(path)
            self.positions[i]=pos+len(path)-1
            self.anc[i,:len(path)+1]=[len(path)]+path
            self.anc7[i]=(list(range(6))+[6+x for x in path])[-7:]
    def predictions(self):
        # For max>=16 near-maximum subtraction is exact by Sterbenz.
        # In (8,16) both top neighbours and the BF16 normalizer are on
        # the 1/16 grid; their differences (<12) are representable too.
        if not np.isfinite(self.maxima).all() or float(self.maxima.min())<=8:
            logits=mx.array(self.g.view(self.logits,np.uint16,(self.m,128000))).view(mx.bfloat16)
            return greedy(logits).tolist()
        return self.answers.tolist()


class NativeEngine:
    def __init__(self,model,a,tok):
        self.lm,self.a,self.tok=model,a,tok
        self.d=None
        if a.device_draft and a.limit_draft:
            raise ValueError("The device drafter requires complete request history")
        if a.device_draft and a.draft not in ('df','dual','smart','dsq'):
            raise ValueError("Device drafts require DFlash2 or DSpark GGUF")
        if getattr(a,'cycles',0) and not a.device_draft:
            raise ValueError("GPU iteration control requires --device-draft")
        neural=a.draft not in ('none','lookup')
        if neural:
            cls=DFlash2 if a.draft in ('df','dual','smart') else DSpark
            path=os.environ["DFLASH" if cls is DFlash2 else "DSPARK"]
            if a.draft=='dsq':path=os.environ["DSPARK_GGUF"]
            self.d=cls(path,model.model.embed_tokens,freq=frequencies(a.vocab_policy,a.model),
                       vocab=a.vocab,topk=a.k,window=a.limit_draft,
                       refit=getattr(a,"refit",None),activity=getattr(a,"activity",None))
        if getattr(a,"draft_calibration",None):
            if not neural or cls is not DFlash2 or getattr(a,"refit",None):
                raise ValueError("Calibration requires the original DFlash2 Q4_0")
            from draft_tune import install
            install(self.d,a.draft_calibration,getattr(a,"draft_strength",1.))
        self.lookup=a.draft in ("lookup","dual","mix")
        self.m=1 if a.draft=='none' else a.tree+1 if a.tree else a.block
        if a.strict and (self.m!=8 or getattr(a,"screen",None)):
            raise ValueError("Strict native mode requires eight rows and a full greedy head")
        self.v=Verifier(model,self.m,"foldz1" if a.strict else a.mode,dual=self.m>=8,
                        draft=(self.d,a) if a.device_draft else None,compact=getattr(a,"compact",False),
                        indirect=getattr(a,"icb",False),screen=getattr(a,"screen",None),hint=getattr(a,"hint",0),
                        placement=getattr(a,"placement",0),fuse_sandwich=getattr(a,"fuse_sandwich",0),
                        share=getattr(a,"shared_weights",None),audit_share=getattr(a,"audit_share",False),
                        metadata=getattr(a,"metadata",None),tied=getattr(a,"tied",False))
        if getattr(a,"prefill_packed",None):
            from shared_weights import set_prefill
            set_prefill(self.lm,a.prefill_packed)
        if getattr(a,"prefill_fusion",None):
            if not getattr(a,"prefill_packed",None):
                raise ValueError("Grouped prefill requires --prefill-packed")
            from packed_fusion import configure
            configure(self.lm,a.prefill_fusion)
        if self.v.device and self.v.compact:
            # Only these draft arrays are used by MLX during prefix processing:
            # fc, hnorm, ctxkv, knorm. All other copies live on the native graph.
            for attr in ("layers","norm","pred","succ","head","ids","mask_embed","sel","embed"):
                setattr(self.d,attr,None)
            mx.synchronize()
            mx.clear_cache()
        self.alloc=self.v.g.mb()
        self.v.small=None
        if getattr(a,"elastic",None):
            from elastic import narrow
            self.v.small=narrow(self.v,a)
        self.on_tokens=None

    def finish_prompt(self,prompt):
        """Run the last prompt token on the prepacked target, before drafting.

        All eight rows are copies of one independent root. There are no
        guessed prompt words or accepted proposals in this pass. Because
        K/V writes keep absolute offsets, committing row 0 also works for
        a partially rotated 256-token window.
        """
        from engine import prefill_steps
        from prompt_ops import options,stage
        v=self.v
        if not v.advance or v.m!=8 or v.screen:
            raise ValueError("Native prompt tail requires a full M8 device verifier with cycles")
        pos=len(prompt)-1
        flags=options(getattr(self.a,"prompt_ops",None))
        self.prompt_joined=False
        side=next((k for k in flags if k.startswith(("joint","near"))),None)
        if "short" in flags and 4<=pos<=128:
            side="jointgroup4"
        if side and 4<=pos<=512:
            from prompt_joint import finish
            return finish(self,prompt,flags,side)
        _,ctx,taps=prefill_steps(self.lm,prompt,True,False,flags)
        if "stage" in flags:stage(ctx,taps)
        v.reset(ctx,pos)
        del ctx
        v.prepare(prompt[-1],pos,[])
        v.inputs[:]=prompt[-1]
        v.positions[:]=pos
        v.anc[:,0]=1
        v.anc[:,1]=np.arange(v.m)
        v.anc7[:,:6]=np.arange(6)
        v.anc7[:,6]=6+np.arange(v.m)
        v.g.run("embed","advance")
        # The fast case has the same BF16 separation proof as decode.
        if ("top" in flags and np.isfinite(v.maxima[0]) and v.maxima[0]>8
                and not getattr(self.a,"audit_logits",False)):
            first=int(v.answers[0])
        else:
            logits=mx.array(v.g.view(v.logits,np.uint16,(v.m,128000))[0:1]).view(mx.bfloat16)
            first=int(greedy(logits).item())
        if not 0<=first<128000:raise ValueError("Invalid prompt winner")
        tail=mx.array(v.features[0].copy()).view(mx.bfloat16).reshape(5,1,1,2048)
        taps=[mx.concatenate([prefix,tail[i]],axis=1) for i,prefix in enumerate(taps)]
        v.prepare(first,pos+1,[0])
        v.g.run("commit","draft_ctx")
        return first,None,taps

    def execute(self,case,cap):
        # Count actual native dispatches, excluding MLX's internal kernels.
        v=self.v
        def total():
            return v.g.dispatched+(v.small.dispatched if v.small is not None else 0)
        initial=total()
        counters=getattr(v.g,"bound_check",None)
        if counters is not None:counters.fill(0)
        pre=bool(getattr(self.a,"preencode",False))
        if pre:
            if not v.advance or v.small is not None:raise ValueError("Pre-encoding needs a single device graph")
            v.g.preencode(v.advance.cycles)
        try:
            result=self._execute(case,cap)
        finally:
            if pre:
                cleanup=clock()
                hits=v.g.preencode(0)
                cleanup=clock()-cleanup
        if pre:
            ids,ttft,wall,info=result
            info["preencoded_hits"]=hits
            result=ids,ttft,wall+cleanup,info
        sent=total()-initial
        if counters is not None:
            scanned,kept,*errors=counters.tolist()
            if any(errors):raise ArithmeticError(f"Invalid bounded search {errors}")
            result[-1].update(bound_checked=scanned*32,bound_kept=kept,bound_errors=errors)
        prompt=0
        if (getattr(self.a,"native_tail",False) and len(case["tokens"])>1
                and not getattr(self,"prompt_joined",False)):
            names=v.g.names
            prompt=names["advance"]-names["embed"]+names["draft_ctx"]-names["commit"]
        result[-1].update(metal_dispatches=sent,metal_dispatches_prefill=prompt,
                          metal_dispatches_decode=sent-prompt,graph_size=len(v.g.launches),
                          decoder_metadata=v.metadata)
        return result

    def _execute(self,case,cap):
        a,d,v,m=self.a,self.d,self.v,self.m
        prompt=case["tokens"];pos=len(prompt)
        if not prompt or type(cap) is not int or cap<1 or pos+cap>v.cap-16:
            raise ValueError("Use 1..4096 context tokens including the answer")
        if any(not 0<=int(token)<128000 or int(token)!=token for token in prompt):
            raise ValueError("A token is outside the model's vocabulary")
        start=clock()
        if getattr(a,"native_tail",False) and pos>1:
            first,ctx,taps=self.finish_prompt(prompt)
        else:
            first,ctx,taps=prefill(self.lm,prompt,d is not None)
        ids=[first]
        ttft=clock()-start
        if self.on_tokens:self.on_tokens(ids)
        if first==124900 or cap==1:
            return ids,ttft,clock()-start,dict(passes=0,accepted_mean=0.0,accepted=[],sources={},
                verified_rows=0,trace=[],native_bytes=self.alloc,shared_weight_bytes=v.shared_bytes,gpu_ms=[],
                submission_ms=[],cycles_submitted=[],cycles_excess=0,normalized_rows=0,
                conservative_fallback=False,dynamic_additions=0)
        if ctx is not None:v.reset(ctx,pos)
        del ctx
        if v.device:
            v.device.reset(d,taps)
            if v.device.adaptive:v.device.adaptive.reset(prompt+[first])
        if v.advance:return v.advance.run(self,prompt,first,cap,start,ttft,case.get("tools"))
        s=d.new_state() if d and not v.device else None
        guide=None
        if a.draft=="smart":
            from lookup import RequestGuide
            threshold=0 if getattr(a,"guide",None)=="schema" else getattr(a,"min_match",14)
            guide=RequestGuide(prompt,case.get("tools"),self.tok,threshold)
            guide.history.extend(ids)
        lookup=Lookup(prompt+ids) if self.lookup else None
        grammar=ToolGrammar(case['tools'],lambda text:self.tok.encode(text,add_special_tokens=False)) if lookup and case.get("tools") else None
        trace=[]; counts=[]; sources={}; proposed=0; draft_ms=[]; verify_ms=[]; gpu_ms=[]; lows=[]
        prev=[]
        while len(ids)<cap and ids[-1]!=124900:
            t0=clock()
            root=ids[-1]
            if d and not v.device:
                if prev:
                    taps=mx.array(v.features[prev]).view(mx.bfloat16)
                d.commit(s,taps)
                assert s.offset==pos
            tail,match=lookup.propose(m-1) if lookup else ([],0)
            hint=grammar.propose(lookup.ids,m-1) if grammar else []
            if hint and (not tail or match<4):tail,match=hint,5
            if guide:
                tail,source=guide.propose(m-1)
                match=5 if source else 0
            if v.device:
                src="df_gpu"
                v.prepare(root,pos,prev)
                t1=clock()
                start_at="commit" if prev else "draft_block"
                if tail and match>=5 and len(tail)>=m-1:
                    src=source if guide else "lookup"
                    inp=[root]+tail
                    parents=list(range(-1,m-1))
                    v.set(inp,parents,pos,prev)
                    gpu=v.g.run(start_at,"draft_block") if prev else 0
                    gpu+=v.g.run("embed")
                else:
                    gpu=v.g.run(start_at)
                    inp=v.inputs.tolist()
                    parents=v.device.parents_cpu.tolist()
            elif d and not (tail and match>=5 and len(tail)>=m-1):
                src=a.draft
                if a.tree:
                    tree=d.tree(root,s,n=a.block-1,nodes=a.tree,temperature=a.temp)
                    mx.eval(tree.tokens,tree.parents)
                    inp=tree.tokens.tolist()[0];parents=tree.parents.tolist()
                else:
                    inp=[root]+d.propose(root,s,n=m-1).tolist()[0]
                    parents=list(range(-1,m-1))
            else:
                src="lookup" if lookup else "ar"
                inp=[root]+tail
                parents=list(range(-1,m-1))
                if len(inp)<m:inp+=[root]*(m-len(inp))
            if not v.device:
                t1=clock()
                v.set(inp,parents,pos,prev)
                gpu=v.g.run()
            pred=v.predictions()
            rows,out=greedy_path(inp,parents,pred,limit=cap-len(ids),eos=124900)
            n=len(out);prev=rows
            if lookup:lookup.extend(out)
            if guide:guide.history.extend(out)
            if a.trace:trace.append(dict(src=src,pos=pos,ids=inp,parents=parents,pred=pred,accepted=rows))
            ids.extend(out);pos+=n;proposed+=m
            if self.on_tokens:self.on_tokens(out)
            if v.device and v.device.adaptive:v.device.adaptive.update(out)
            counts.append(n)
            stat=sources.setdefault(src,[0,0]);stat[0]+=1;stat[1]+=n
            if a.profile:
                draft_ms.append(1e3*(t1-t0))
                verify_ms.append(1e3*(clock()-t1))
                gpu_ms.append(gpu)
                lows.append(float(v.maxima.min()))
        total=clock()-start
        return ids,ttft,total,dict(passes=len(counts),accepted_mean=sum(counts)/max(1,len(counts)),accepted=counts,
            sources=sources,verified_rows=proposed,draft_ms=draft_ms,verify_ms=verify_ms,trace=trace,native_bytes=self.alloc,
            gpu_ms=gpu_ms,minimum_max_logit=lows,
            dynamic_additions=v.device.adaptive.writes if v.device and v.device.adaptive else 0)

def make_native(a):
    import mlx_lm
    lm,tok=mlx_lm.load(a.model)
    engine=NativeEngine(lm,a,tok)
    def reset():
        mx.synchronize()
        mx.reset_peak_memory()
    return engine.execute,tok,reset,lambda:mx.get_peak_memory()+engine.alloc
