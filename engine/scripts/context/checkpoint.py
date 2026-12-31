"""Opt-in single-user checkpoints of prompt state. No generated text is saved.
An input digest detects a changed prefix. State files are private trusted data.
The footer detects accidental damage; it is not an authentication mechanism.
"""
from pathlib import Path
import hashlib,json,os,struct,sys,time,stat
import numpy as np
from prompts import digest
from setup_model import LAB,FAST
from draftwindow import intervals
MAGIC=b"LFM3C01\n"
def stamp(path):
    with path.open("rb")as f:return hashlib.file_digest(f,"sha256").hexdigest()
def signature(s):
    from importlib.metadata import version
    p=Path(os.environ["TARGET"]);q=s.q
    files=[p/"model.safetensors",p/"config.json",p/"tokenizer.json",Path(os.environ["DFLASH"]),
           LAB/"data/ane/quick/meta.json"]
    if q.a.draft_calibration:files.append(Path(q.a.draft_calibration))
    mods=["stream.py","slices.py","draftwindow.py","checkpoint.py"]
    files.extend(Path(__file__).with_name(name) for name in mods)
    for name in ("packed_qmm.py","prefill17.py","packed_fusion.py","prompt_ops.py","native.py"):
        files.append(FAST/"src"/name)
    files.extend((Path(os.environ["LONG_V2"])/"prefix_cache.py",Path(sys.modules["mlx_lm.models.cache"].__file__)))
    return dict(version=1,mlx=version("mlx"),quant=[4,64],grain=s.grain,proposer=list(q.v.proposer),
        inputs=[stamp(f)for f in files],metal=digest(q.v.g.source.encode()),capacity=q.v.cap-16)
def prefix(ids):
    return digest(np.asarray(ids,dtype="<u4").tobytes())
def require(cond,msg="Invalid or damaged LFM3 prompt checkpoint"):
    if not cond:raise ValueError(msg)
def pack(meta):
    a=json.dumps(meta,sort_keys=True,separators=(",",":")).encode()
    require(len(a)<16384)
    return MAGIC+struct.pack("<I",len(a))+a
def save(s,dest):
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache,RotatingKVCache,ArraysCache
    from metal_graph import bits
    require(not s.busy and s.current=="dual" and s.snapshot and s.draft_snapshot,"No committed block to save.")
    ids,cache,taps,profile=s.snapshot
    n=len(ids)
    require(taps is None and s.draft_snapshot[0]==n and n>=2048)
    t=time.perf_counter()
    meta=signature(s)
    meta.update(n=n,profile=profile,prefix=prefix(ids))
    timesig=time.perf_counter()-t
    require(not dest.exists() and not dest.is_symlink(),"The file already exists. Choose a new path.")
    checksum=hashlib.sha256()
    def put(f,data):
        v=memoryview(data).cast("B")
        checksum.update(v)
        if f.write(v)!=len(v):raise OSError("Short write")
    def create(path,flags):return os.open(path,flags|os.O_NOFOLLOW,0o600)
    with open(dest,"xb",opener=create) as f:
        put(f,pack(meta))
        for c in cache:
            if type(c)is ArraysCache:
                x=c[0]
                require(x.dtype==mx.bfloat16 and x.shape==(1,6,2048))
                put(f,bits(x))
            elif type(c) is KVCache:
                require(c.offset==n)
                for x in c.keys_and_values():
                    require(x.dtype==mx.bfloat16 and x.shape==(1,4,n,128))
                    put(f,bits(x))
            elif type(c)is RotatingKVCache:
                require(c.offset==n and c.max_size==256 and c.keep==0 and c._idx>=256)
                # The next append consumes the most recent 255 rows. Retain
                # a full chronological window, including the previous row.
                for x in (c.keys,c.values):
                    x=c._temporal_order(x)[:,:,-256:,:]
                    require(x.dtype==mx.bfloat16 and x.shape==(1,4,256,128))
                    put(f,bits(x))
            else:raise TypeError(type(c))
        for (a,b),(i,j,k,v) in zip(intervals(n,*s.q.v.proposer),s.draft_snapshot[1],strict=True):
            require((i,j)==(a,b))
            for y in (k,v):
                require(y.dtype==np.float16 and y.shape==(5,4,b-a,128))
                put(f,np.ascontiguousarray(y))
        require(f.write(checksum.digest())==32)
        f.flush();os.fsync(f.fileno())
    return dict(seconds=time.perf_counter()-t,identity_s=timesig,bytes=dest.stat().st_size,n=n,checksum=checksum.hexdigest())

def restore(s,src,tokens):
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache,RotatingKVCache,ArraysCache
    require(not s.busy and not s.use_backup and s.q.v.proposer[0] and sys.byteorder=="little")
    s.clear()
    n,profile=s.point(len(tokens)-1)
    require(n>=2048,"No reusable block for this request.")
    require(not src.is_symlink()and src.is_file(),"Expected a regular local checkpoint file.")
    t=time.perf_counter();checksum=hashlib.sha256()
    q=s.q
    def get(f,size):
        x=f.read(size)
        require(len(x)==size)
        checksum.update(x)
        return x
    def array(f,shape,draft=False):
        x=np.empty(shape,dtype=np.float16 if draft else np.uint16)
        v=memoryview(x).cast("B")
        require(f.readinto(v)==len(v))
        checksum.update(v)
        return x
    def opener(path,flags):return os.open(path,flags|os.O_NOFOLLOW)
    with open(src,"rb",opener=opener)as f:
        size=os.fstat(f.fileno()).st_size
        require(get(f,len(MAGIC))==MAGIC)
        length=struct.unpack("<I",get(f,4))[0]
        require(0<length<16384)
        meta=json.loads(get(f,length))
        require(meta["n"]==n and meta["prefix"]==prefix(tokens[:n]) and meta["profile"]==json.loads(json.dumps(profile)),
                "The saved prefix or reduction mode differs from this request.")
        expected=signature(s)
        timesig=time.perf_counter()-t
        require(all(meta.get(k)==v for k,v in expected.items()),"The model, program or configuration has changed.")
        segments=intervals(n,*q.v.proposer)
        byte_count=13*6*2048*2+(6*n+5*256)*2048+sum(b-a for a,b in segments)*10240
        require(size==f.tell()+byte_count+32)
        state=[];ki=0
        def bf(x):return mx.array(x).view(mx.bfloat16)
        for c in q.lm.make_cache():
            if type(c)is ArraysCache:
                val=bf(array(f,(1,6,2048)))
                state.append(ArraysCache.from_state(([val],None,None)))
                mx.eval(val)
                continue
            local=(ki%2==1)
            require(type(c)is (RotatingKVCache if local else KVCache))
            kv=[]
            for buf in (q.v.kc,q.v.vc):
                x=array(f,(1,4,256 if local else n,128))
                if not local:q.v.viewkv(buf,ki)[:,:n]=x[0]
                kv.append(bf(x))
                mx.eval(kv[-1])
            if local:state.append(RotatingKVCache.from_state((*kv,n,0,256,256)))
            else:state.append(KVCache.from_state((*kv,n)))
            ki+=1
        require(ki==11 and len(state)==24)
        draft=[(a,b,array(f,(5,4,b-a,128),True),array(f,(5,4,b-a,128),True))for a,b in segments]
        require(f.read(32)==checksum.digest()and f.read(1)==b"")
    s.current="dual"
    s.snapshot=(tuple(tokens[:n]),state,None,profile)
    s.draft_snapshot=(n,draft)
    return dict(seconds=time.perf_counter()-t,identity_s=timesig,bytes=size,n=n,checksum=checksum.hexdigest())
