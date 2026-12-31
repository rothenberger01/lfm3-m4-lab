"""Bound the PROPOSER only. All target full-attention heads stay unbounded.

Physical layout = [stable first S rows][rolling W rows + 16 transient masks].
For position x>=S, addr(x)=S+(x-S) mod (W+16). At most W past rows
and 16 temporary positions are simultaneously live. Offsets used by RoPE
always refer to absolute positions, never to the physical row number.
"""
import numpy as np
def intervals(n,w,s):
    if n<=w+s:return [(0,n)] if n else []
    return [(0,s),(n-w,n)] if s else [(n-w,n)]
def position(t,w,s):
    return t if t<s else s+(t-s)%(w+16)
def needed(n,point,old,w,s,backup=0):
    blocks=[]
    for a,b in sorted(set(intervals(point,w,s)+intervals(n,w,s)+intervals(backup,w,s))):
        a=max(a,old)
        if a>=b:continue
        if blocks and a<=blocks[-1][1]:
            blocks[-1]=(blocks[-1][0],max(blocks[-1][1],b))
        else:blocks.append((a,b))
    return blocks

class Taps:
    """Retain tapped activations only if the live or sealed draft will read
    them. Target attention is evaluated for every input row as before."""
    def __init__(self,n,point,old,w,s,backup=0):
        self.parts=[]
        self.ranges=needed(n,point,old,w,s,backup)
    def add(self,start,rows,arrays):
        import mlx.core as mx
        for l,r in self.ranges:
            a,b=max(start,l),min(start+rows,r)
            if a>=b:continue
            assert len(arrays)==5 and all(v.shape==(1,rows,2048) for v in arrays)
            # Compact using a real copy. A view here could retain an entire chunk.
            data=[mx.array(x[:,a-start:b-start]) for x in arrays]
            mx.eval(data)
            self.parts.append((a,b,data))
    def select(self,a,b):
        import mlx.core as mx
        parts=[t for l,r,t in self.parts if a<=l<r<=b]
        assert parts and sum(x[0].shape[1] for x in parts)==b-a
        return [mx.concatenate(batch,axis=1)for batch in zip(*parts,strict=True)]
def patch(name,code,bufs,args,cap,w,s):
    from ring import one
    pitch=s+w+16
    assert args["CAP"]==cap and 0<=s<=2048 and w>=32
    args["CAP"]=pitch
    if name in ("datt","dqkv"):
        indices=(2,3) if name=="datt"else (6,7)
        bufs=list(bufs)
        for ix in indices:
            buf,offs=bufs[ix]
            assert offs%(4*cap*128*2)==0
            layer=offs//(4*cap*128*2)
            assert 0<=layer<5
            bufs[ix]=(buf,layer*4*pitch*128*2)
    if name in ("dkv","dqkv"):
        addr=f"(pos<{s}u?pos:{s}u+((pos-{s}u)%{w+16}u))"
        code=one(code,"(layer*4+index)*CAP+pos",f"(layer*4+index)*CAP+{addr}")
    elif name=="datt":
        # Keep all temporary mask rows even at the exact window boundary.
        code=one(code,"for(uint src=sg;src<logical_len;src+=32){",f"""
const uint omit=prefix>{s+w}u?prefix-{s+w}u:0u;
for(uint scan=sg;scan<logical_len-omit;scan+=32){{
    const uint src=scan<{s}u?scan:{s}u+((scan+omit-{s}u)%{w+16}u);""")
    else:raise ValueError(name)
    return code,bufs

def reset(worker,d,taps):
    import mlx.core as mx
    from metal_graph import bits
    v=worker.q.v;dev=v.device
    w,s=v.proposer
    pitch=w+s+16
    n=worker.length;old=worker.step["draft_reused"]
    if not isinstance(taps,Taps):
        assert all(tuple(x.shape)==(1,n-old,2048)for x in taps)
    dest=[dev.g.view(i,np.float16,(5,4,pitch,128))for i in (dev.k,dev.val)]
    # Target's immutable prompt checkpoint may be older than this request's
    # mutable ring. Preserve at most S+W rows per sealed draft checkpoint.
    point=worker.step["saved"]if worker.dual else 0
    assert 0<=old<=point<=n
    if old:
        assert worker.draft_snapshot and worker.draft_snapshot[0]==old
        cache=worker.draft_snapshot[1]
    else:cache=[]
    backup=worker.step.get("backup",0)
    merged=needed(n,point,old,w,s,backup)
    if isinstance(taps,Taps):assert merged==taps.ranges
    worker.step["draft_projected"]=sum(b-a for a,b in merged)
    for a,b in merged:
        z=d.new_state();z.offset=a
        d.commit(z,taps.select(a,b)if isinstance(taps,Taps)else [x[:,a-old:b-old] for x in taps])
        mx.eval(z.keys,z.values)
        assert z.offset==b and z.keys.shape[2]==b-a
        cache=cache+[(a,b,bits(z.keys),bits(z.values))]
    def choose(a,b):
        parts=[[],[]];need=a
        for low,high,keys,values in cache:
            start=max(a,low);end=min(b,high)
            if start<end:
                assert need==start
                for arr,seq in zip((keys,values),parts):
                    seq.append(arr[:,:,start-low:end-low])
                need=end
        assert need==b
        return tuple(np.concatenate(seq,axis=2)if len(seq)>1 else seq[0] for seq in parts)
    def save_at(at):
        return (at,[(a,b,*(x.copy() for x in choose(a,b)))for a,b in intervals(at,w,s)])
    if backup:
        if backup>old:worker.draft_backup=save_at(backup)
        elif backup==old:worker.draft_backup=worker.draft_snapshot
        assert worker.draft_backup and worker.draft_backup[0]==backup
    else:worker.draft_backup=None
    if point>old:
        worker.draft_snapshot=save_at(point)
    if not point:worker.draft_snapshot=None
    for a,b in intervals(n,w,s):
        arrays=choose(a,b)
        assert arrays[0].dtype==np.float16 and arrays[1].dtype==np.float16
        offset=position(a,w,s)
        count=min(pitch-offset,b-a)
        for buf,z in zip(dest,arrays):
            buf[:,:,offset:offset+count]=z[:,:,:count]
            if count<b-a:
                buf[:,:,s:s+b-a-count]=z[:,:,count:]
    worker.step["draft_snapshot_bytes"]=sum(x.nbytes+y.nbytes for _,_,x,y in worker.draft_snapshot[1])if point else 0
    if backup:
        worker.step["draft_backup_bytes"]=sum(x.nbytes+y.nbytes for _,_,x,y in worker.draft_backup[1])

def verify_map(w=1024,s=64):
    # Check wrap and alias boundaries without approximating GPU arithmetic.
    checks=0
    for n in sorted({0,1,7,s,s+1,s+w-1,s+w,s+w+1,s+w+16,s+w+17,2048,4095,8192,16640,32000,65241}):
        logical=[t for a,b in intervals(n,w,s) for t in range(a,b)]
        physical=[position(i,w,s)for i in logical+list(range(n,n+16))]
        assert len(physical)==len(set(physical)) and all(0<=i<s+w+16 for i in physical)
        assert len(logical)==min(n,s+w)
        assert logical==(list(range(min(n,s)))+list(range(max(s,n-w),n)))
        checks+=len(physical)
    return checks
