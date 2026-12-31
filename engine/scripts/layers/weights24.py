"""Optional local cold-start acceleration. Cache ONLY per-row norms and exact
eligibility bitsets, never weight values, user prompts or K/V state.
The hash covers the input bytes actually used for all 97 packed projections.
The comparison runner requires this cache. A single ask can prepare rows on demand.
"""
import hashlib,struct,sys
from setup_model import DATA,WORK,Path,np,digest,json
from analysis_tri import dump
from time import perf_counter
META=WORK/"weights-aux.json"
BIN=WORK/"weights-aux.bin"
def spec(g):
    shapes=[];h=hashlib.sha256(b"layers24.aux.1")
    for i in range(g.names["embed"],g.names["advance"]):
        name,w,d,t,args=g.launches[i]
        if not name.startswith("q_"):continue
        src=args[0]
        n,k=map(int,name.split("_")[2:4])
        h.update(name.encode("utf-8"))
        h.update(struct.pack("<Q",g.sizes[src]))
        h.update(g.view(src,np.uint8))
        shapes.append((src,n,k))
    assert len(shapes)==len(set(s[0]for s in shapes))==97
    return shapes,h.hexdigest()

def pack(g,shapes):
    chunks=[]
    for a,n,k in shapes:
        z=g.packed24[a];assert z[:3]==[a,a,a]
        norm=g.view(z[-1],np.float32)
        assert norm.shape==(n,)and np.isfinite(norm).all()
        chunks.append(norm.astype("<f4",copy=False).tobytes())
        for mapping in [g.precision_cache,g.narrow_meta]:
            flag=mapping[a,n,k]
            assert flag.shape==(n//8,k//128)
            chunks.append(np.packbits(flag).tobytes())
    return b"".join(chunks)

def unpack(g,shapes,data):
    # Validate the entire input before allocating any extra graph buffers.
    j=0;ops=[];sizes={};fast={}
    for a,n,k in shapes:
        v=np.frombuffer(data,dtype="<f4",count=n,offset=j);j+=4*n
        assert np.isfinite(v).all() and v.min()>=0
        m=n*k//1024
        for mapping in [sizes,fast]:
            nb=(m+7)//8
            h=np.frombuffer(data,dtype=np.uint8,count=nb,offset=j);j+=nb
            mapping[a,n,k]=np.unpackbits(h,count=m).view(bool).reshape(n//8,k//128)
        assert not (sizes[a,n,k]&~fast[a,n,k]).any()
        ops.append((a,v))
    assert j==len(data)
    g.packed24={a:[a,a,a,g.copy(v)] for a,v in ops}
    g.precision_cache=sizes;g.narrow_meta=fast;g.raw_head=False

def try_prepare(q,meta=META,blob=BIN):
    if not meta.is_file() or not blob.is_file():return "absent"
    try:manifest=json.loads(meta.read_text())
    except (OSError,ValueError):return "bad-manifest"
    if not isinstance(manifest,dict) or manifest.get("layout")!=1 or blob.stat().st_size!=manifest.get("bytes") or blob.stat().st_size>8<<20:
        return "unexpected-size"
    a=blob.read_bytes()
    if digest(a)!=manifest.get("sha256"):return "modified"
    g=q.v.g
    shapes,key=spec(g)
    if key!=manifest.get("packed_sha256"):return "different-checkpoint"
    unpack(g,shapes,a)
    return "ready"
def build():
    from setup_model import quick
    from resident24 import prepare
    q=quick()
    g=q.v.g
    t=perf_counter();shapes,key=spec(g);check_s=perf_counter()-t
    t=perf_counter();prepare(q,False);base=perf_counter()-t
    data=pack(g,shapes)
    if BIN.exists():assert BIN.read_bytes()==data
    else:
        with BIN.open("xb")as f:f.write(data)
    if META.exists():
        meta=json.loads(META.read_text())
        assert meta["packed_sha256"]==key and meta["sha256"]==digest(data)
    else:
        dump(META,dict(layout=1,bytes=len(data),packed_sha256=key,sha256=digest(data),
             matrices=len(shapes),measured_initial_s=base,fingerprint_s=check_s))
    # Verify the regenerated metadata and original have identical bytes.
    del g.packed24,g.precision_cache,g.narrow_meta
    assert try_prepare(q)=="ready"
    assert pack(g,shapes)==data
    print("Validated",len(data),"bytes for",len(shapes),"matrices. Fingerprint",round(check_s,3),"vs setup",round(base,3))
if __name__=="__main__":build()
