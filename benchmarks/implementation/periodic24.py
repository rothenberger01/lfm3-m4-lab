"""Optional input-only proposal for columns whose labels are absent from
the schema. No translation, pretrained classifier, cached responses or
test identifiers. The same greedy graph checks every suggested continuation.
"""
from carry24 import Carry,EOS,now
from slot_match24 import parse,Options
from process_metrics import state,memory
from setup_model import digest

class Switch(Exception):pass
class Periodic(Carry):
    variant=None
    def run(self,c,mode,rep=0,*,fault=None):
        if not self.variant or not c.get("tools")or mode=="quick":return super().run(c,mode,rep,fault=fault)
        assert self.resume and fault is None and mode=="hybrid"
        t=now()
        slots=parse(c["tokens"],c["tools"])
        if not slots:
            # Charge the extra parse even when it decides to keep the old path.
            dt=now()-t
            r=super().run(c,mode,rep)
            r["total_ms"]+=dt;r["ttft_ms"]+=dt
            return r
        q=self.quick
        self.prompt=c["tokens"];self.tools=c["tools"]
        self.held=None
        origin=q.finish_prompt
        def save(tokens):
            r=origin(tokens)
            self.held=r[2]
            return r
        q.finish_prompt=save
        try:return self.walk(c,mode,rep,slots,t)
        finally:
            q.on_tokens=None
            del q.finish_prompt
            self.held=self.tools=self.prompt=None
    def walk(self,c,mode,rep,slots,t):
        q=self.quick
        prompt,tools,cap=self.prompt,self.tools,c["cap"]
        info=dict(moved=False,offset=None,prefix_n=None,copy_ms=0.,suffix=[],
                  predicted_gain_ms=None,disagreement=None,retry=False,fault=None,
                  proposal=self.variant,cols=len(slots[1]),num_rows=len(slots[2]))
        prefix=[];first=None;hint=None;at=None
        matcher=Options(slots,self.variant)
        def observe(block):
            nonlocal first,at,hint
            if not prefix:first=now()-t
            prefix.extend(block)
            result=matcher.accept(block)
            if not result or prefix[-1]==EOS or len(prefix)>=cap:return
            if len(prefix)>1 and q.v.advance.regs[4]:return
            order,hint,at=result
            left=min(cap-len(prefix),len(hint)-at)
            if left<=0 or self.plan.gain(left)<=0:return
            info.update(moved=True,offset=at,prefix_n=len(prefix),
                        assignment=order,predicted_gain_ms=self.plan.gain(left))
            raise Switch
        q.on_tokens=observe
        try:
            try:ids,_,_,stats=q.execute(dict(tokens=prompt,tools=tools),cap)
            finally:q.on_tokens=None
            assert ids==prefix
            accepted=stats["accepted"]
            widths=[8]*len(accepted)
            info["conservative"]=stats.get("conservative_fallback",False)
        except Switch:
            ids=prefix
            counts=[]
            if len(ids)>1:
                adv=q.v.advance
                counts=adv.counts[:int(adv.regs[2])].tolist()
                assert sum(counts)==len(ids)-1
            info["prefix_counts"]=counts
            ok=self.verify(ids,len(prompt),cap,hint,at,info)
            assert ok
            accepted=counts+[n for w,n in info["suffix"]]
            widths=[8]*len(counts)+[w for w,n in info["suffix"]]
        elapsed=now()-t
        assert 0<first<elapsed and len(ids)<=cap and (ids[-1]==EOS or len(ids)==cap)
        assert sum(accepted)==len(ids)-1 and all(1<=n<=w for w,n in zip(widths,accepted,strict=True))
        return dict(id=c["id"],input_hash=digest(str(prompt).encode()),rep=rep,cap=cap,mode=mode,ids=ids,
            n=len(ids),eos=ids[-1]==EOS,ttft_ms=first,total_ms=elapsed,tps=1000*(len(ids)-1)/(elapsed-first),
            accepted=accepted,passes=len(accepted),path=widths,transfer=info,thermal_state=state(),**memory())
