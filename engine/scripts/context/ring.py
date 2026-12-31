"""Long-context graph. Specialize only the layout and the full-attention reduction.
Imports pinned source into a private module. Does not edit the installed engine."""
from pathlib import Path
import os, importlib.util
import numpy as np
import mlx.core as mx
from setup_model import settings,load,FAST,DATA,digest
from metal_graph import Graph,bits,metal
import json
V2=Path(os.environ["LONG_V2"])
def module(file,tag):
    spec=importlib.util.spec_from_file_location(tag,file)
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj)
    return obj
def one(s,old,new):
    if s.count(old)!=1:raise RuntimeError("Expected one match: "+old)
    return s.replace(old,new)
def commit(s):
    # Between M8 blocks CTL[0]-n is the common prefix. When candidate
    # slots wrap, both sides must wrap, including non-contiguous paths.
    s=one(s,"uint offset=(head*CAP+CTL[0]-n)*128+ch;",r"""
    const uint iLayer=head>>2;
    const bool sw=(iLayer&1u)!=0;
    const uint pitch=sw?512u:uint(CAP);
    const uint plane=4u*(((iLayer+1u)>>1)*uint(CAP)+(iLayer>>1)*512u)+(head&3u)*pitch;
    const uint offset=(plane*128u)+ch;
    const uint origin=CTL[0]-n;""")
    return one(s,"uint dst=offset+128*j, src=offset+128*CTL[10+j];",r"""
        const uint from=origin+CTL[10+j],to=origin+j;
        const uint dst=offset+128u*(sw?(to&511u):to);
        const uint src=offset+128u*(sw?(from&511u):from);""")
def offset(i,cap,ring):
    return 4*(((i+1)//2)*cap+(i//2)*512) if ring else 4*i*cap
def make(capacity=32768,ring=True,optimized=True,heads=2,attention=None,window=0,sink=64,tile=None):
    if not __debug__:raise RuntimeError("Requires assertions")
    if capacity not in (4096,8192,16384,32768,65536,131072,262144):raise ValueError(capacity)
    if capacity>65536 and (not ring or not window):
        raise ValueError("Large profiles require local-layer rings and a bounded draft")
    if mx.__version__!="0.33.0"or mx.device_info()["device_name"]!="Apple M4":
        raise RuntimeError("M4/MLX 0.33.0 needs revalidation on any other host")
    if os.environ.get("MLX_SDPA_BLOCKS","") not in ("","0","64"):raise RuntimeError("Unsupported SDPA")
    cap=capacity+16
    if window and not(32<=window and 0<=sink<=2048 and window+sink<capacity):raise ValueError((window,sink))
    draft_pitch=window+sink+16 if window else cap
    plane=offset(11,cap,ring)
    long=(V2/"attention_long.metal").read_text() if attention is None else attention
    native=module(FAST/"src/native.py","_liquid_context")
    class Layout(Graph):
        def bytes(self,n,data=None):
            if window and data is None and n==5*4*cap*128*2:
                n=5*4*draft_pitch*128*2
                self.d_replaced=getattr(self,"d_replaced",0)+1
            if ring and data is None and n==11*4*cap*128*2:
                n=plane*128*2
                self.replaced=getattr(self,"replaced",0)+1
            return super().bytes(n,data)
        def add(self,name,sig,code,bufs,w,t,h=1,**args):
            if window and name in ("datt","dkv","dqkv"):
                from draftwindow import patch
                code,bufs=patch(name,code,bufs,args,cap,window,sink)
            if ring and name=="commit_state":
                code=commit(code)
            return super().add(name,sig,code,bufs,w,t,h,**args)
    class KV(native.Verifier):
        def __init__(self,*a,**kw):
            self.skip=0
            super().__init__(*a,**dict(kw,capacity=capacity))
            assert not ring or self.g.replaced==2
            assert self.cap==cap and self.m==8 and self.dual
            assert all(self.g.sizes[i]==plane*128*2 for i in (self.kc,self.vc))
            self.kv_bytes=2*plane*128*2
            assert not window or self.g.d_replaced==2
            self.proposer=(window,sink)
            assert all(self.g.sizes[i]==5*4*draft_pitch*128*2 for i in (self.device.k,self.device.val))
            self.draft_bytes=5*4*draft_pitch*128*4
        def attention(self,a,sw,idx):
            assert sw==bool(idx%2)
            key=(self.kc,offset(idx,cap,ring)*128*2)
            val=(self.vc,key[1])
            g=self.g;m=self.m
            name="sw"if sw else"fa"
            pitch=512 if sw and ring else cap
            norm=metal("qkpack").split("} else {\n    // (head, sequence)")[0]+"}\n"
            norm=one(one(norm,"uint(OLDK_shape[2])","CTL[0]"),"prev + M","CAP")
            if sw and ring:norm=one(norm,"stride + prev + pos","stride + ((prev + pos)&511u)")
            freq=self.xr if sw else g.copy(a.rope._freqs.astype(mx.float32))
            g.add("prepare_"+name,"T PROJ,T WQ,T WK,uint CTL,uint POS,float FREQ,T* Q,T* KC,T* VC,T* GATE",
                  norm,[self.proj,g.copy(a.q_norm.weight),g.copy(a.k_norm.weight),self.ctl,self.pos,freq,self.q,key,val,self.gate],
                  m*20*32,128,M=m,SW=sw,OFFSETS=True,CAP=pitch)
            sig="T Q,T Kcache,T Vcache,T GATE,uint PATH,uint CTL,T* Y"
            buf=[self.q,key,val,self.gate,self.paths,self.ctl,self.z]
            if sw:
                code=one(one(metal("gqa2"),"uint(Kcache_shape[2]) - M","CTL[0]"),"SLOT[0]","CTL[1]")
                for k in ("K","V"):
                    code=one(one(code,k+"cache_strides[1]","(CAP*128)"),k+"cache_strides[2]","128")
                if ring:
                    code=one(code,"const float4 key =","src &= 511u;\n    const float4 key =")
                g.add("attention_sw",sig,code,buf,1024,1024,m*8,M=m,WINDOW=True,RING=True,TREE=True,CAP=pitch)
            else:
                from shared import add
                add(g,long,buf,cap,tile,heads=heads,tree_width=m)
        def viewkv(self,ident,i):
            plane0=offset(i,cap,ring)
            plane1=offset(i+1,cap,ring)
            return self.g.view(ident,np.uint16,(plane,128))[plane0:plane1].reshape(4,-1,128)
        def reset(self,ctx,pos,origin=None):
            if pos+self.m>cap:raise ValueError("Context exceeds allocation")
            self.origin=getattr(ctx,"origin",max(0,pos-257))if origin is None else origin
            cv=self.g.view(self.conv,np.uint16,(13,6+self.m,2048))
            mx.eval(ctx)
            for (kind,i),state in zip(self.kinds,ctx,strict=True):
                if kind=="conv":cv[i,:6]=bits(state)[0]
                else:
                    if getattr(self,"direct_kv",False)and not i%2:
                        assert state==() and self.fragment
                        continue
                    assert len(state)==2
                    for buf,x in zip((self.kc,self.vc),state,strict=True):
                        arr=self.viewkv(buf,i)
                        if i%2:
                            # _temporal_order can include discarded rows. The
                            # verifier may only read the last window plus M.
                            take=min(256,x.shape[2])
                            assert take==min(pos,256)
                            if ring:arr[:,np.arange(pos-take,pos)&511]=bits(x[:,:,-take:,:])[0]
                            else:arr[:,pos-take:pos]=bits(x[:,:,-take:,:])[0]
                        else:
                            start=self.skip if getattr(self,"fragment",False) else 0
                            assert x.shape[2]==pos-start and 0<=self.skip<=pos
                            if self.skip<pos:
                                if getattr(self,"by_head",False):
                                    assert start==self.skip and x.shape[1]==4
                                    for head in range(4):
                                        arr[head,self.skip:pos]=bits(x[0,head])
                                else:arr[:,self.skip:pos]=bits(x[:,:,self.skip-start:,:])[0]
    native.Graph=Layout;native.Verifier=KV
    p=settings()
    lm,tok=load()
    q=native.NativeEngine(lm,p,tok)
    q.a.preencode=True
    q.v.g.l24layers=lm.model.layers
    if optimized:
        from weights24 import try_prepare
        from resident24 import prepare
        from engine24 import build
        q.l24cache=try_prepare(q)
        prepare(q,False)
        q.base=q.v.g
        cfg=json.loads((DATA/"v24.json").read_text())["v24"]["narrow"]
        q.v.g=build(q.base,cfg)
    return q
