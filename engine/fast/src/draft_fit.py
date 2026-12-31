"""Optional proposal-only quantizer. No model writes and no prompt data."""
import os
from pathlib import Path
import mlx.core as mx
from qmetal import _kernel
from drafter import _GGUF,_dflash_key


class Refit(_GGUF):
    def __init__(self,path,policy="lsq",report=None,activity=None):
        super().__init__(path)
        self.report=report
        self.activity=activity or {}
        self.policy=policy
        self.hf=Path(os.environ["DFLASH_FULL"])
        self.full=mx.load(str(self.hf/"model.safetensors"))
    def get(self,name):
        packed=super().get(name)
        if not isinstance(packed,tuple):return packed
        if self.policy=="ffonly" and "ffn_" not in name:return packed
        if self.policy=="attn" and "ffn_" in name:return packed
        codes,scale,bias=packed
        true=self.full[_dflash_key(name)]
        n,k=true.shape
        if 'attn_q.' in name or 'attn_k.' in name:
            true=true.reshape(-1,64,2,k).transpose(0,2,1,3).reshape(n,k)
        if scale.shape!=(n,k//32) or true.dtype!=mx.bfloat16:raise ValueError("Unexpected DFlash checkpoint")
        act=self.activity.get(name)
        if act is not None and act.shape!=(k,):raise ValueError((name,act.shape))
        report=self.report is not None
        idx,s,cost=_kernel("draft_fit","W P D Activity","Q S Cost")(
            inputs=[true,codes,scale,act if act is not None else mx.ones((1,),mx.float32)],
            template=[("K",k),("SCANS",8),("ITERS",3),("REPORT",report),("ACT",act is not None)],
            grid=(n*k,1,1),threadgroup=(256,1,1),
            output_shapes=[codes.shape,scale.shape,(scale.size,2) if report else (1,)],
            output_dtypes=[mx.uint32,mx.float16,mx.float32])
        out=idx,s,-8*s
        mx.eval(out)
        if report:
            info=mx.sum(cost,axis=0)
            worse=mx.sum(cost[:,1]>cost[:,0])
            better=mx.sum(cost[:,1]<cost[:,0])
            mx.eval(info,worse,better)
            self.report(dict(weight=name,n=n*k,groups=n*k//32,before=info[0].item(),
                     after=info[1].item(),improved=better.item(),worse=worse.item()))
        return out
