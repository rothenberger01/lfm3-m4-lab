"""Grouped-query attention with one prefix K/V table shared by many anchors."""
import mlx.core as mx


def broadcast_attention(q,ck,cv,k,v,mask):
    """The matching reference operation from Student.hidden."""
    n=q.shape[0]
    shape=(n,*ck.shape[1:])
    keys=mx.concatenate([mx.broadcast_to(ck,shape),k],axis=2)
    vals=mx.concatenate([mx.broadcast_to(cv,shape),v],axis=2)
    return mx.fast.scaled_dot_product_attention(q,keys,vals,scale=q.shape[3]**-.5,mask=mask)


def shared_attention(q,ck,cv,k,v,mask,*,mode="mixed"):
    """Replace the broadcast, concatenate and SDPA operations in Student.

    q       [batch,16,8,128]     RoPE already applied
    ck, cv  [1,4,context,128]    one shared chronological teacher prefix
    k, v    [batch,4,16,128]     temporary, padded, independent per anchor
    mask    [batch,1,1,context+16] additive causal mask from Student

    'mixed' uses the input dtype for both GEMMs and FP32 for softmax.
    'compact' also stores scores and probabilities in the input dtype.
    'wide' expands operands to FP32, useful for numerical checks.
    """
    n,h,width,d=q.shape
    _,g,t,dim=ck.shape
    block=k.shape[2]
    if (h%g or d!=dim or ck.shape!=(1,g,t,d) or cv.shape!=ck.shape or
        k.shape!=(n,g,block,d) or v.shape!=k.shape or mask.shape!=(n,1,1,t+block)):
        raise ValueError("Expected shared context and one independent local block per anchor")
    if mode not in ("compact","mixed","wide"):
        raise ValueError("Unknown attention precision")
    dtype=q.dtype
    if mode=="wide":
        q,ck,cv,k,v=(a.astype(mx.float32) for a in (q,ck,cv,k,v))
    # The consecutive h/g query heads in each group share one KV head.
    # Fold their positions into the row axis so the context GEMM needs
    # only g matrices, independent of the number of anchors.
    rows=width*(h//g)
    queries=q.reshape(n,g,rows,d).transpose(1,0,2,3)
    ctx=(queries.reshape(g,n*rows,d)@ck[0].transpose(0,2,1)).reshape(g,n,rows,t)
    local=queries@k.transpose(1,0,3,2)
    scores=mx.concatenate([ctx,local],axis=-1)
    if mode!="compact":
        scores=scores.astype(mx.float32)
    # Exactly one softmax over BOTH terms. The prefix cutoff may differ
    # per anchor. The 16 temporary K/V positions are always visible.
    z=scores*(d**-.5)+mask.transpose(1,0,2,3).astype(scores.dtype)
    probs=mx.softmax(z,axis=-1).astype(q.dtype)
    a,b=mx.split(probs,[t],axis=-1)
    prefix=(a.reshape(g,n*rows,t)@cv[0]).reshape(g,n,rows,d)
    own=b@v.transpose(1,0,2,3)
    return (prefix+own).transpose(1,0,2,3).reshape(n,h,width,d).astype(dtype)
