"""Apply small, offline-trained corrections to the proposal model only.

Supports RMS and short-convolution arrays and relative corrections to the
scales of Q4_0 *draft* matrices. Only optional auxiliary modules add launches.
No access to the target weights, embedding, vocabulary head or token IDs.
"""
import mlx.core as mx
import numpy as np

VECTORS = ("an", "fn", "qn", "kn", "attn_base", "ffn_base")
LINEARS = ("qkv", "o", "gu", "down", "attn_dynamic", "ffn_dynamic")


def tensors(d):
    if not d.is_df2 or not d.gguf or d.group != 32 or len(d.layers)!=5:
        raise ValueError("Draft calibration needs DFlash2 Q4_0.")
    out = {k:getattr(d,k) for k in ("norm","hnorm","fc","sel")}
    for i,layer in enumerate(d.layers):
        for k in VECTORS+LINEARS:
            out[f"{i}_{k}"]=layer[k]
    return out


def assign(d,key,new):
    if key[0].isdigit():
        i,attr=key.split("_",1)
        d.layers[int(i)][attr]=new
    else:
        setattr(d,key,new)


def install(d,file,strength=1.):
    if not np.isfinite(strength) or abs(strength)>5:
        raise ValueError("Unsafe strength")
    original=tensors(d)
    changed={}
    positions={}
    mixer=None
    adapter=None
    local=None
    extras={}
    lags=None
    with np.load(file,allow_pickle=False) as ck:
        if int(ck['version'])!=1:
            raise ValueError("Unsupported draft calibration file")
        for key in ck.files:
            if key in ("version","recipe"):continue
            if key=="local_value":
                from draft_local import install as install_local
                local=install_local(ck[key],strength)
                continue
            if key in ("ctx_scale","ctx_norm","edge_basis"):
                extras[key]=ck[key]
                continue
            if key=="draft_ab":
                from draft_rank import install as install_adapter
                adapter=install_adapter(ck[key],strength)
                continue
            if key=="mix_slots":
                from draft_mix import install as install_mix
                mixer=install_mix(ck[key],strength)
                continue
            if key.startswith("slot_"):
                positions[key]=ck[key]
                continue
            if key=="lags":
                lags=ck[key]*np.float32(strength)
                if lags.shape!=(5,3,256) or not np.isfinite(lags).all():
                    raise ValueError("Invalid lag correction")
                continue
            if key not in original:raise KeyError(key)
            v=original[key]
            corr=ck[key]
            matrix=isinstance(v,tuple)
            shape=v[1].shape if matrix else v.shape
            if corr.shape!=shape or corr.dtype!=np.float32 or not np.isfinite(corr).all():
                raise ValueError(f"Unexpected correction for {key}")
            a=mx.array(corr)*float(strength)
            if matrix:
                # Each group's 32 codes are unchanged. Keep exact Q4_0
                # symmetry including the implicit bias used by MLX.
                s=(v[1].astype(mx.float32)*(1.+a)).astype(mx.float16)
                changed[key]=(v[0],s,-8*s)
            else:
                changed[key]=(v.astype(mx.float32)+a).astype(mx.float16)
    if not changed and lags is None and not positions and mixer is None and adapter is None and not extras and local is None:
        raise ValueError("No corrections to apply")
    d.local_value=local
    d.adapter=adapter
    d.mixer=mixer
    d.lags=lags
    mx.eval(changed)
    if not all(bool(mx.all(mx.isfinite(x[1] if isinstance(x,tuple) else x)).item()) for x in changed.values()):
        raise ValueError("Draft calibration overflow")
    for key,new in changed.items():assign(d,key,new)
    if positions:
        from draft_slots import tables,fields
        if set(positions)!=dict(fields()).keys():raise ValueError("Unknown DFlash2 slot correction")
        d.position=tables(d,positions,strength)
    # First rebuild the shared baseline. Optional context-only deltas
    # are applied after both new projections have been materialized.
    d.knorm=mx.stack([l["kn"] for l in d.layers])[:,None,None,:]
    if any(k.endswith("_qkv") for k in changed):
        d.ctxkv=tuple(mx.concatenate([l["qkv"][j][2048:] for l in d.layers],axis=0)
                      for j in range(3))
    mx.eval(d.ctxkv,d.knorm)
    if extras:
        from draft_context import install as install_extra
        install_extra(d,extras,strength)
    return len(changed)+len(positions)+len(extras)+int(mixer is not None)+int(adapter is not None)+int(local is not None)
