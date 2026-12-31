"""A single request starts in the optimized M8 graph. An optional
handoff happens only at a confirmed boundary of the live greedy stream.
Only prompts and schema are available for matching. No persistent service.
"""
import os, json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from metal_chooser import ConfirmedPrefix, Transfers, WIDTHS
from metal_policy import Pool, mx, mlx_lm, native, greedy_path, memory, state
from measure import now, EOS, row_hint

class _Move(Exception):
    """Local control flow, only raised after the command buffer completed."""

class Hybrid:
    def __init__(self, data):
        pricing=json.loads((data/"transfer-prices.json").read_text())
        self.plan=Transfers(pricing)
        meta=json.loads((data/"quick/meta.json").read_text())
        assert not meta["diff_except_repeats"]
        params=SimpleNamespace(**meta["params"])
        params.draft_calibration=os.environ.get("TASOR_CALIBRATION") or None
        params.model=os.environ["TARGET"]
        assert params.native_tail and params.block==8 and params.cycles==3
        mx.set_cache_limit(params.cache_mb*1024**2)
        lm,tok=mlx_lm.load(params.model)
        pool=Pool()
        # Pack the unmodified checkpoint into general verification graphs
        # first. The M8 constructor then repacks the prompt model in place.
        self.graphs={w:pool.construct(lm,None,w) for w in WIDTHS[::-1]}
        self.quick=native.NativeEngine(lm,params,tok)
        self.prices=pricing
        self.plan.cover(4095)

    def copy_prefix(self,n,ids,first_width):
        """The final output ID is the next root, not a cached position."""
        q=self.quick.v
        target=self.graphs[first_width]
        assert target.cap==q.cap and n<=4096
        if len(ids)>1:
            # The GPU advance kernel updates control words after accepting.
            # Commit only the accepted path. Do not run the drafter.
            assert q.controls[0]==n and q.controls[3]==ids[-1]
            assert q.controls[1]==(n-q.origin)%256
            assert q.advance.regs[0]==len(ids) and q.advance.regs[4]==0
            q.g.run("commit","draft_ctx")
        shape=(11,4,q.cap,128)
        for src,dest in ((q.kc,target.kc),(q.vc,target.vc)):
            a=q.g.view(src,np.uint16,shape)
            b=target.g.view(dest,np.uint16,shape)
            b[:,:,:n]=a[:,:,:n]
        target.short[:]=q.g.view(q.conv,np.uint16,(13,6+q.m,2048))[:,:6]
        target.origin=q.origin

    def verify(self,ids,prompt_n,cap,hint,at,info):
        pos=prompt_n+len(ids)-1
        width=self.plan.cover(min(cap-len(ids),len(hint)-at))[1]
        t=now()
        self.copy_prefix(pos,ids,width)
        info["copy_ms"]=now()-t
        info["copy_bytes"]=(2*11*4*pos*128+13*6*2048)*2
        old=0
        rows=[]
        while len(ids)<cap and ids[-1]!=EOS:
            remain=cap-len(ids)
            left=min(remain,len(hint)-at)
            if left<=0:return False
            w=self.plan.cover(left,old)[1]
            v=self.graphs[w]
            root=ids[-1]
            if old and w!=old:
                prev=self.graphs[old]
                prev.prepare(root,pos,rows)
                prev.g.run("commit","embed")
                rows=[]
                v.short[:]=prev.short
                v.origin=prev.origin
            seq=[root]+(hint[at:at+w-1]+[EOS]*(w-1))[:w-1]
            parents=list(range(-1,w-1))
            v.set(seq,parents,pos,rows)
            v.g.run(0 if rows else "embed")
            rows,part=greedy_path(seq,parents,v.predictions(),limit=remain,eos=EOS)
            assert 1<=len(part)==len(rows)<=w
            ids.extend(part)
            info["suffix"].append([w,len(part)])
            if part!=hint[at:at+len(part)]:
                info["disagreement"]=len(ids)
                return False
            at+=len(part)
            pos+=len(part)
            old=w
        return True

    def run(self,c,mode,rep=0,*,fault=None):
        assert mode in ("hybrid","quick")
        prompt=c["tokens"]
        cap=c["cap"]
        assert 1<len(prompt)<4096 and len(prompt)+cap<4096 and cap>1
        # Deliberately exclude labels, expected arguments and task name.
        request={"tokens":prompt,"tools":c.get("tools")}
        q=self.quick
        info=dict(moved=False,offset=None,prefix_n=None,copy_ms=0.,suffix=[],
                  predicted_gain_ms=None,disagreement=None,retry=False,fault=fault)
        t=now()
        hint=row_hint(prompt,request["tools"]) if mode=="hybrid" else []
        if fault is not None:
            assert 0<fault<len(hint)-1
            hint[fault]=int(hint[fault]==0)
        prefix=[]
        first_ms=None
        if hint:
            match=ConfirmedPrefix(hint)
            def observe(block):
                nonlocal first_ms
                if not prefix:first_ms=now()-t
                prefix.extend(block)
                match.accept(block)
                if not match.length or prefix[-1]==EOS or len(prefix)>=cap:return
                if len(prefix)>1 and q.v.advance.regs[4]:return
                n=min(cap-len(prefix),len(hint)-match.length)
                gain=self.plan.gain(n)
                if n>0 and gain>0:
                    info.update(moved=True,offset=match.length,prefix_n=len(prefix),
                                predicted_gain_ms=gain)
                    raise _Move
            q.on_tokens=observe
        else:
            q.on_tokens=None
        before=now()
        try:
            try:
                ids,ttft,_,raw=q.execute(request,cap)
            finally:
                q.on_tokens=None
            if first_ms is None:first_ms=before-t+ttft*1000.
            if hint:assert ids==prefix
            accepted=raw.get("accepted",[1]*(len(ids)-1))
            widths=[8]*len(accepted)
            info["conservative"]=raw.get("conservative_fallback",False)
        except _Move:
            # No token from our new graph has been delivered externally.
            ids=prefix
            counts=[]
            if len(ids)>1:
                adv=q.v.advance
                counts=adv.counts[:int(adv.regs[2])].tolist()
                assert sum(counts)==len(ids)-1
            info["prefix_counts"]=counts
            complete=self.verify(ids,len(prompt),cap,hint,match.length,info)
            if not complete:
                # Buffer the tentative suffix. On a miss recompute with the
                # original M8 engine and charge the retry to this request.
                info["retry"]=True
                retry,_,_,raw=q.execute(request,cap)
                assert retry[:info["prefix_n"]]==ids[:info["prefix_n"]]
                info["tentative_agreed"]=retry[:len(ids)]==ids
                ids=retry
                accepted=raw.get("accepted",[1]*(len(ids)-1))
                widths=[8]*len(accepted)
                info["conservative"]=raw.get("conservative_fallback",False)
            else:
                accepted=counts+[k for _,k in info["suffix"]]
                widths=[8]*len(counts)+[w for w,_ in info["suffix"]]
        total=now()-t
        assert first_ms>0 and sum(accepted)==len(ids)-1
        assert len(ids)<=cap and (len(ids)==cap or ids[-1]==EOS)
        assert all(1<=k<=w for w,k in zip(widths,accepted,strict=True))
        return dict(id=c["id"],input_hash=sha256(str(prompt).encode()).hexdigest(),rep=rep,cap=cap,
                    mode=mode,ids=ids,n=len(ids),eos=ids[-1]==EOS,ttft_ms=first_ms,total_ms=total,
                    tps=(len(ids)-1)*1000/(total-first_ms),accepted=accepted,passes=len(accepted),
                    path=widths,transfer=info,thermal_state=state(),**memory())
