"""Turn one independent teacher trajectory into causally masked draft lessons.

The causal input to each anchor a consists of taps[:a] and tokens[a]. The
teacher's shortlist and subsequent tokens can be used ONLY by the loss.
Multiple anchors in one training gradient are unrelated to inference timing.
"""
import numpy as np
import mlx.core as mx


def source(file):
    with np.load(file,allow_pickle=False) as f:
        assert int(f["version"])==1
        p=int(f["prompt_len"])
        n=int(f["output_len"])
        tok=f["tokens"]
        k=f["top_ids"]
        z=f["top_bits"]
        taps=f["taps"]
    assert p>=1 and n>=2 and p+n<=4096 and tok.shape==(p+n,)
    assert k.shape[0]==n-1 and k.shape==z.shape
    assert k.dtype==np.int32 and z.dtype==np.uint16
    assert taps.shape==(p+n-1,5,2048) and taps.dtype==np.uint16
    assert np.array_equal(tok[p+1:],k[:,0])
    assert np.all(k>=0) and np.all(k<128000)
    return p,n,tok,k,z,taps


def lessons(file,words,rng,*,count=32,depth=5,negatives=8192,top=16,
            max_ctx=512,groups=None,ordered=False,work_weight=None,output_layer=None):
    p,n,tok,k,z,taps=source(file)
    if max_ctx<len(taps):raise ValueError(f"Prompt too long for training bucket: {file}")
    if not 1<=depth<=7 or k.shape[1]<top:raise ValueError("Incorrect draft supervision geometry")
    slots=np.arange(n-1,dtype=np.int32)
    if not ordered:rng.shuffle(slots)
    full=np.zeros((max_ctx,10240),np.uint16)
    full[:len(taps)]=taps.reshape(len(taps),-1)
    x=mx.array(full).view(mx.bfloat16)
    if output_layer is not None:
        from final_hidden import targets
        final=targets(output_layer,taps,p)
        if final.shape!=(n-1,2048):raise ValueError("Wrong hidden output length")
    for i,start in enumerate(range(0,len(slots),count)):
        if groups is not None and i>=groups:break
        pick=slots[start:start+count]
        if len(pick)<count:
            # Pad with one real anchor to avoid empty, all-masked attention.
            # Its weight in the loss is zero.
            pick=np.pad(pick,(0,count-len(pick)),mode="edge")
        rows=pick[:,None]+np.arange(depth,dtype=np.int32)
        valid=(rows<n-1) & (np.arange(count)[:,None]+start<n-1)
        rows=np.minimum(rows,n-2)
        truth=k[rows,:top]
        logits=z[rows,:top]
        required=np.unique(truth)
        if len(required)>negatives:raise ValueError("Increase --vocab or reduce --top")
        extras=words[:negatives+len(required)]
        extra=extras[~np.isin(extras,required,assume_unique=True)][:negatives-len(required)]
        vocab=np.sort(np.concatenate((required,extra)))
        ix=np.searchsorted(vocab,truth).astype(np.int32)
        assert vocab.shape==(negatives,) and np.array_equal(vocab[ix],truth)
        t=p+pick
        visible=dict(taps=x,anchor=mx.array(tok[t]),pos=mx.array(t))
        labels=dict(ids=mx.array(vocab),parent=mx.array(tok[p+rows]),truth=mx.array(ix),
                    teacher=mx.array(logits).view(mx.bfloat16),valid=mx.array(valid))
        if output_layer is not None:
            # Future rows are never part of the input dictionary.
            labels["future_hidden"]=final[mx.array(rows)]
        if work_weight is not None:
            if work_weight.shape!=(n-1,depth):raise ValueError("Mismatched work schedule")
            mask=(rows<n-2)&valid
            labels["work_weight"]=mx.array(np.where(mask,work_weight[pick],np.float32(0.)))
        yield visible,labels
