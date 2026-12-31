"""Specialize kernels ahead of the decode loop. A single FFI call runs the graph."""
from pathlib import Path
from ctypes import (CDLL, c_void_p as Ptr, c_char_p as Text, c_int as Int, c_size_t as Size,
                    c_float, c_double, c_ubyte, POINTER)
import numpy as np
import mlx.core as mx

ROOT=Path(__file__).resolve().parent
lib=CDLL(str(ROOT.parent/"bin/lfm4.dylib"))

def declare(name,ret,*args):
    f=getattr(lib,"lfm_"+name)
    f.argtypes=list(args)
    f.restype=ret
    return f

new=declare("new",Ptr)
delete=declare("delete",None,Ptr)
error=declare("error",Text,Ptr)
library=declare("library",Int,Ptr,Text)
kernel=declare("kernel",Int,Ptr,Text)
buffer=declare("buffer",Int,Ptr,Size,Ptr)
ptr=declare("ptr",Ptr,Ptr,Int)
size=declare("size",Size,Ptr,Int)
launch=declare("launch",Int,Ptr,Int,Int,Int,Int,Int,POINTER(Int),POINTER(Int))
run=declare("run",c_double,Ptr,Int,Int,Int)

def bits(x):
    if isinstance(x,mx.array):
        if x.dtype==mx.bfloat16:x=x.view(mx.uint16)
        return np.ascontiguousarray(mx.contiguous(x))
    return np.ascontiguousarray(x)

class Graph:
    def __init__(self,indirect=False,hint=0,placement=0):
        self.hint=hint
        self.indirect=indirect
        self.placement=placement
        self.constants=set()
        self.dispatched=0
        self.g=new()
        if not self.g:raise RuntimeError("No MTLDevice available")
        self.sizes={};self.sources={};self.launches=[];self.names={}
        self.source=None
    def mirror(self,indirect=False,hint=0,placement=0):
        """Share all state with a second, serially executed command list."""
        other=object.__new__(Graph)
        other.__dict__=self.__dict__.copy()
        other.g=declare("mirror",Ptr,Ptr)(self.g)
        other.indirect,other.hint=indirect,hint
        other.constants=self.constants.copy()
        other.dispatched=0
        other.source=None
        other.placement=placement
        return other
    def __del__(self):
        if self.g:delete(self.g)
    def check(self,num):
        if num<0: raise RuntimeError(error(self.g).decode(errors='replace'))
        return num
    def bytes(self,n,data=None):
        if n<1 or (data is not None and n!=data.nbytes):raise ValueError(n)
        i=self.check(buffer(self.g,n,None if data is None else data.ctypes.data))
        self.sizes[i]=n
        if data is not None and n>=65536:self.constants.add(i)
        return i
    def copy(self,tensor):
        x=bits(tensor)
        return self.bytes(x.nbytes,x)
    def view(self,idx,dtype=np.uint16,shape=-1):
        self.constants.discard(idx)
        address=ptr(self.g,idx)
        if not address:raise ValueError("Host view of private or missing Metal storage")
        arr=np.frombuffer((c_ubyte*self.sizes[idx]).from_address(address),dtype=dtype)
        return arr.reshape(shape)
    def mb(self,all_buffers=False):
        return size(self.g,int(all_buffers))
    def preencode(self,cycles):
        return self.check(declare("preencode",Int,Ptr,Int)(self.g,cycles))
    def add(self,name,signature,source,bufs,w,t,h=1,**special):
        """A signature contains 'scalar_type name' pairs. Append * to denote writes."""
        if self.source is not None: raise RuntimeError("Graph is immutable after compile()")
        uniforms=[]
        for k,v in special.items():
            if type(v)==bool: uniforms.append(f"constexpr bool {k}={'true' if v else 'false'};")
            else: uniforms.append(f"constexpr int {k}={v};")
        args=[]
        for i,s in enumerate(signature.split(',')):
            tp,x=s.strip().split()
            access="device" if tp.endswith('*') else "device const"
            if tp.endswith('*'):
                b=bufs[i]
                self.constants.discard(b[0] if isinstance(b,tuple) else b)
            args.append(f"{access} {tp.rstrip('*')}* {x} [[buffer({i})]]")
        if len(args)!=len(bufs):raise ValueError((name,signature,bufs))
        for k,tp in (("thread_index_in_simdgroup","uint"),("simdgroup_index_in_threadgroup","uint"),
                     ("thread_position_in_grid","uint3"),("threadgroup_position_in_grid","uint3"),
                     ("thread_index_in_threadgroup","uint"), ("thread_position_in_threadgroup","uint3")):
            if k in source:args.append(f"{tp} {k} [[{k}]]")
        code="kernel void "+name+"("+", ".join(args)+"){\n"+"\n".join(uniforms)+"\n"+source+"\n}\n"
        if self.sources.setdefault(name,code)!=code:raise ValueError("Conflicting kernel "+name)
        self.launches.append((name,w,h,t,bufs))
    def mark(self,name):self.names[name]=len(self.launches)
    def compile(self):
        if self.placement:
            upload=declare("place",Int,Ptr,POINTER(Int),Int,Int)
            ids=sorted(self.constants)
            # Bound the temporary scratch space used by a production graph.
            for start in range(0,len(ids),8):
                group=ids[start:start+8]
                self.check(upload(self.g,(Int*len(group))(*group),len(group),self.placement))
        self.source="#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\nusing namespace metal;\nusing T=bfloat;\n"+'\n'.join(self.sources.values())
        self.check(library(self.g,self.source.encode()))
        if self.indirect:self.check(declare("enable_icb",Int,Ptr)(self.g))
        if self.hint:
            specialize=declare("specialize",Int,Ptr,Text,Int)
            threads={}
            for name,w,h,t,bufs in self.launches:
                if t%32:raise ValueError("Specialization requires multiples of the SIMD width")
                threads[name]=max(threads.get(name,0),t,self.hint)
            kernels={k:self.check(specialize(self.g,k.encode(),threads[k])) for k in self.sources}
        else:
            kernels={k:self.check(kernel(self.g,k.encode())) for k in self.sources}
        for name,w,h,t,bufs in self.launches:
            idx=[];off=[]
            for b in bufs:
                i,j=b if isinstance(b,tuple) else (b,0)
                idx.append(i);off.append(j)
            arr=Int*len(idx)
            self.check(launch(self.g,kernels[name],w,h,t,len(idx),arr(*idx),arr(*off)))
        if self.indirect:self.check(declare("seal_icb",Int,Ptr)(self.g))
    def without_drafter(self,reps=1,*,chain=False):
        # Commit K/V + convolution and update draft context as usual. A
        # request-local schema or suffix has already populated the tree.
        sections=declare("sections",c_double,Ptr,Int,Int,Int,Int,Int)
        if reps!=1 and not chain:raise ValueError("Repeated paths need an on-device proposer")
        last=self.names["chain" if chain else "embed"]
        ms=self.check(sections(self.g,0,len(self.launches),reps,self.names["draft_block"],last))
        self.dispatched+=reps*(len(self.launches)-last+self.names["draft_block"])
        return ms
    def run(self,first=0,end=None,reps=1):
        if isinstance(first,str):first=self.names[first]
        if isinstance(end,str):end=self.names[end]
        stop=len(self.launches) if end is None else end
        ms=self.check(run(self.g,first,stop,reps))
        self.dispatched+=reps*(stop-first)
        return ms

def metal(name):return (ROOT/(name+".metal")).read_text()
