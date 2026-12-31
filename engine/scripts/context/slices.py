"""Split only the final prefill chunk. Preserve the unsplit Q4 reduction.

A chunk of C vectors and a chunk of R<C vectors can use different split-K
algorithms. The old reduction must be selected by C even when fewer vectors
are submitted. Only the row dimension of the work grid uses R.
"""
from contextlib import contextmanager
from functools import lru_cache
from threading import get_ident
BLOCK=2048
# All ordered LFM3 projections in this model. Feed-forward in/out, gate,
# Q, K, V, O, convolution in/out. Rows are independent of weight packing.
SHAPES=((7680,2048),(2048,7680),(16,2048),(2048,2048),(512,2048),(6144,2048))
@lru_cache(2049)
def signature(size):
    # For m>=128 all matrices in this pinned model use the matrix kernel.
    # Compute the class without importing a GPU runtime in the offline audit.
    assert 128<=size<=BLOCK
    # Closed form certified in Schedule.lean, also compared to the archive.
    out=2 if size==128 else 1
    gate=32 if size<=512 else 16 if size<=1024 else 8
    kv=8 if size==128 else 4 if size<=256 else 2 if size<=512 else 1
    return tuple(("matrix",s)for s in (1,out,gate,out,kv,1))
def cut(pos,grain,first=False):
    base=pos//BLOCK*BLOCK
    if not grain or (base==0 and not first):return base,None
    assert grain in (32,64,128,256,512)
    n=pos-base
    reserve=32 if grain==32 else 128
    m=(n-reserve)//grain*grain
    if m<128:return base,None
    # An address and a numeric class together identify a reusable cut.
    return base+m,(base,signature(n))
def copy_state(c,clone):
    from mlx_lm.models.cache import KVCache
    if type(c)is not KVCache or c.offset%c.step==0:return clone(c)
    # Truncate the unused tail. The next append must allocate new storage.
    k,v=c.keys_and_values()
    assert k.shape[2]==v.shape[2]==c.offset
    return KVCache.from_state((k,v,c.offset))
@contextmanager
def source_size(full,actual,grouped=True,banked=True):
    import packed_qmm as proj
    import packed_fusion as fusion
    if full==actual:
        yield
        return
    assert 32<=actual<full<=BLOCK and 128<=full
    assert signature(full)==tuple(proj.dispatch(full,r,k) for r,k in SHAPES)
    old=proj.qmm
    groups=fusion.partitions
    raw=proj.partitions
    owner=get_ident()
    def bank(m,rows,k):
        if get_ident()!=owner or m!=actual:return raw(m,rows,k)
        assert (rows,k) in SHAPES
        return raw(full,rows,k)
    def fused(m,rows,k):
        if get_ident()!=owner:return groups(m,rows,k)
        assert m==actual and (rows,k) in SHAPES
        return groups(full,rows,k)
    def dispatch(x,p,n,k,first,rows,gated=False,*,variant="tile",source_rows=None):
        if get_ident()!=owner:
            return old(x,p,n,k,first,rows,gated,variant=variant,source_rows=source_rows)
        assert (rows,k) in SHAPES and (source_rows or x.size//k)==actual
        return old(x,p,n,k,first,rows,gated,variant=variant,source_rows=full)
    proj.qmm=dispatch
    if grouped:fusion.partitions=fused
    if banked:proj.partitions=bank
    try:yield
    finally:
        proj.qmm=old
        fusion.partitions=groups
        proj.partitions=raw
def pieces(start,stop):
    while start<stop:
        end=min((start//BLOCK+1)*BLOCK,stop)
        yield start,end
        start=end
