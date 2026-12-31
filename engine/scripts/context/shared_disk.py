"""Serialize only committed input for Arena(shared=True), never generated rows.

One full-attention prefix is stored once. The previous 2048 boundary and a
finer cut, when present, need their own convolution, local and draft states.
All rows are emitted and read in head order from the persistent Metal planes.
Checksums detect accidental damage. Only open your own private local files.
"""
from checkpoint import signature as old_signature,prefix,require,stamp
from draftwindow import intervals
import hashlib,json,os,sys,time,stat,struct
from pathlib import Path
import numpy as np

MAGIC=b"LFM3S02\n"
BLOCK=2048
def signature(s):
    sig=old_signature(s)
    sig.update(version=2,layout="kv-head-major",source=[
        stamp(Path(__file__).with_name(f))for f in
        ("directkv.py","arena.py","ring.py","shared_disk.py")])
    return sig

def check_worker(s):
    require(not s.busy and getattr(s,"owner",None)is not None and s.use_backup and
            not s.unaligned and s.grain==32 and s.q.v.proposer==(1024,64) and sys.byteorder=="little",
            "This checkpoint requires a sequential shared KV stream with the default settings.")

def meta_size(meta):
    n=meta["n"]
    return n*6*2048+len(meta["states"])*(13*6*2048*2+5*256*2048+1088*10240)

def planes(s,n):
    # Each head is contiguous. Slicing the 4 heads together would make
    # readinto require a second allocation proportional to the whole prefix.
    for key in (0,2,4,6,8,10):
        for plane in s.owner.planes[key][1]:
            require(plane.flags.c_contiguous and plane.dtype==np.uint16 and 0<n<plane.shape[1])
            for head in plane:
                yield head[:n]

def save(s,dest):
    check_worker(s)
    from mlx_lm.models.cache import RotatingKVCache,ArraysCache
    from arena import Flat
    from metal_graph import bits
    import mlx.core as mx
    require(s.current=="dual" and s.snapshot and s.draft_snapshot,"No committed state to save.")
    ids,_,_,profile=s.snapshot
    n=len(ids)
    require(n>=BLOCK,"Saving requires a committed block of 2,048 input tokens.")
    require(not dest.exists() and not dest.is_symlink(),"Choose a new checkpoint path.")
    t=time.perf_counter()
    cuts=[(s.snapshot,s.draft_snapshot)]
    if profile is not None:
        require(s.backup and s.draft_backup and len(s.backup[0])==n//BLOCK*BLOCK)
        cuts.append((s.backup,s.draft_backup))
    meta=dict(model=signature(s),n=n,states=[])
    for (tokens,cache,taps,mode),(k,draft)in cuts:
        require(k==len(tokens) and tokens==ids[:k] and len(cache)==24 and taps is None)
        require((k%BLOCK==0)==(mode is None))
        meta["states"].append(dict(n=k,profile=mode,prefix=prefix(tokens)))
    ts=time.perf_counter()-t
    header=json.dumps(meta,sort_keys=True,separators=(",",":")).encode()
    require(0<len(header)<16384)
    total=len(MAGIC)+4+len(header)+meta_size(meta)+32
    checksum=hashlib.sha256()
    def put(raw):
        v=memoryview(raw).cast("B");checksum.update(v)
        if f.write(v)!=len(v):raise OSError("Short write")
    def opener(path,flags):return os.open(path,flags|os.O_NOFOLLOW,0o600)
    mx.synchronize()
    with open(dest,"xb",opener=opener)as f:
        put(MAGIC+struct.pack("<I",len(header))+header)
        for x in planes(s,n):put(x)
        for (_,cache,_,_),(k,draft)in cuts:
            for c in cache:
                if type(c)is Flat:
                    require(c.plane is not None and c.offset>=k)
                elif type(c)is ArraysCache:
                    x=c[0]
                    require(x.shape==(1,6,2048)and x.dtype==mx.bfloat16)
                    put(bits(x))
                elif type(c)is RotatingKVCache:
                    require(c.offset==k and c._idx==256 and c.max_size==256 and c.keep==0)
                    for x in (c.keys,c.values):
                        require(x.shape==(1,4,256,128) and x.dtype==mx.bfloat16)
                        put(bits(x))
                else:raise TypeError(type(c))
            for (a,b),(i,j,key,val) in zip(intervals(k,1024,64),draft,strict=True):
                require((a,b)==(i,j))
                for x in (key,val):
                    require(x.dtype==np.float16 and x.shape==(5,4,b-a,128))
                    put(np.ascontiguousarray(x))
        require(f.write(checksum.digest())==32 and f.tell()==total)
        f.flush();os.fsync(f.fileno())
    return dict(seconds=time.perf_counter()-t,identity_s=ts,bytes=total,n=n,
                checkpoints=[v["n"]for v in meta["states"]],checksum=checksum.hexdigest())

def restore(s,src,tokens):
    check_worker(s)
    from mlx_lm.models.cache import KVCache,RotatingKVCache,ArraysCache
    from arena import Flat
    import mlx.core as mx
    s.clear();s.current=None
    require(not src.is_symlink()and src.is_file(),"Expected a regular local checkpoint file.")
    limit,profile=s.point(len(tokens)-1)
    require(limit>=BLOCK,"Too few shared input tokens to restore this checkpoint.")
    t=time.perf_counter()
    checksum=hashlib.sha256()
    def get(size):
        x=f.read(size);require(len(x)==size);checksum.update(x)
        return x
    def read_plane(x):
        v=memoryview(x).cast("B")
        require(f.readinto(v)==len(v));checksum.update(v)
        return x
    def small(shape):
        x=read_plane(np.empty(shape,dtype=np.uint16))
        val=mx.array(x).view(mx.bfloat16)
        mx.eval(val)
        return val
    def opener(path,flags):return os.open(path,flags|os.O_NOFOLLOW)
    with open(src,"rb",opener=opener)as f:
        st=os.fstat(f.fileno())
        require(stat.S_ISREG(st.st_mode))
        require(get(len(MAGIC))==MAGIC,"Unexpected file format for shared KV.")
        length=struct.unpack("<I",get(4))[0]
        require(0<length<16384)
        meta=json.loads(get(length))
        require(isinstance(meta,dict)and set(meta)=={"model","n","states"})
        n=meta["n"]
        require(type(n)is int and BLOCK<=n<=s.q.v.cap-16 and n%32==0)
        cuts=meta["states"]
        bounds=[n]+([n//BLOCK*BLOCK]if n%BLOCK else [])
        require(type(cuts)is list and [c["n"]for c in cuts]==bounds)
        require(all((b%BLOCK==0)==(c["profile"]is None)for b,c in zip(bounds,cuts)))
        require(st.st_size==f.tell()+meta_size(meta)+32)
        compatible=[]
        for c in cuts:
            k=c["n"]
            same=c["profile"]is None or (c["profile"]==json.loads(json.dumps(profile))and(k==limit or s.early_prefix))
            compatible.append(same and k<=limit and c["prefix"]==prefix(tokens[:k]))
        require(compatible[-1],"Saved document prefix has changed.")
        require(meta["model"]==signature(s),"The model, program or configuration has changed.")
        ts=time.perf_counter()-t
        mx.synchronize()
        for x in planes(s,n):read_plane(x)
        stored=[]
        for cut,valid in zip(cuts,compatible,strict=True):
            k=cut["n"];cache=[];i=0
            for c in s.q.lm.make_cache():
                if type(c)is ArraysCache:
                    v=ArraysCache.from_state(([small((1,6,2048))],None,None))
                else:
                    if type(c)is KVCache:
                        v=Flat(s.owner.planes[i]);v.offset=k
                    else:
                        require(type(c)is RotatingKVCache)
                        kv=[small((1,4,256,128))for _ in range(2)]
                        v=RotatingKVCache.from_state((*kv,k,0,256,256))
                    i+=1
                cache.append(v)
            require(i==11 and len(cache)==24)
            draft=[]
            for a,b in intervals(k,1024,64):
                kv=[read_plane(np.empty((5,4,b-a,128),dtype=np.float16))for _ in range(2)]
                draft.append((a,b,*kv))
            if valid:
                item=(tuple(tokens[:k]),cache,None,profile if cut["profile"]is not None else None)
                stored.append((item,(k,draft)))
        require(f.read(32)==checksum.digest()and f.read(1)==b"","Corrupt document checkpoint.")
    s.snapshot,s.draft_snapshot=stored[0]
    if len(stored)>1:s.backup,s.draft_backup=stored[1]
    s.current="dual"
    return dict(seconds=time.perf_counter()-t,identity_s=ts,bytes=st.st_size,n=n,selected=len(s.snapshot[0]),
                checkpoints=bounds,checksum=checksum.hexdigest())
