"""Fast affine matrix multiplication with optional scalar replay near BF16 boundaries."""
import mlx.core as mx
from qmetal import _kernel
def colnorm(w):
    return mx.sqrt(mx.sum(mx.square(mx.dequantize(*w,group_size=64,bits=4,dtype=mx.float32)),axis=-1))

def guarded(x, w, norms, *, band=4, sp=4, bn=16, report=False):
    m=x.size//x.shape[-1];k=x.shape[-1];n=w[0].shape[0]
    assert x.dtype==mx.bfloat16 and n%bn==0 and k%512==0 and 1<=m<=16
    assert sp in (1,2,4,8) and bn in (8,16,32)
    xr=mx.sqrt(mx.mean(mx.square(x.astype(mx.float32)),axis=-1)) if band else norms
    shape=x.shape[:-1]+(n,)
    # RAW may be an unused compiler argument, keep its dummy allocation tiny.
    return _kernel("guarded","X W S B WN XR","Y RAW")(
        inputs=[x,*w,norms,xr],
        template=[("T",x.dtype),("M",m),("K",k),("N",n),("SP",sp),("BN",bn),
                  ("BAND",band),("REPLAY",bool(band)),("REPORT",report)],
        grid=(n//bn*sp*32,1,1),threadgroup=(sp*32,1,1),
        output_shapes=[shape,shape if report else (1,)],output_dtypes=[x.dtype,mx.float32])

def packed_guard(x,p,norms,*,band=4,sp=4,bn=16,center=False,report=False,scaled=False):
    m=x.size//x.shape[-1];k=x.shape[-1];n=p.shape[0]*16
    assert 1<=m<=16 and k%128==0 and p.shape==(n//16,k//128,288)
    assert sp in (1,2,4,8) and bn in (8,16,32)
    xr,xs=_kernel("gsums","X","XR XS")(
        inputs=[x],template=[("T",x.dtype),("K",k)],
        grid=(m*256,1,1),threadgroup=(256,1,1),
        output_shapes=[(m,),(m,k//64)],output_dtypes=[mx.float32,mx.float32])
    shape=x.shape[:-1]+(n,)
    return _kernel("packed_guard","X P WN XR XS","Y RAW")(
        inputs=[x,p,norms,xr,xs],
        template=[("T",x.dtype),("M",m),("K",k),("N",n),("SP",sp),("BN",bn),
                  ("BAND",band),("REPLAY",bool(band)),("REPORT",report),("CENTER",center),("SCALED",scaled)],
        grid=(n//bn*sp*32,1,1),threadgroup=(sp*32,1,1),
        output_shapes=[shape,shape if report else (1,)],output_dtypes=[x.dtype,mx.float32])
