"""Submit a small number of dependent iterations for one greedy stream."""
from time import perf_counter as clock
import numpy as np
from metal_graph import metal

class Advance:
    def __init__(self,v,a):
        self.v=v
        self.cycles=a.cycles
        self.trace=a.trace
        g=v.g;m=v.m
        if not 1<=self.cycles<=16 or a.draft not in ('df','dsq'):
            raise ValueError("Device control requires --device-draft, df or dsq, 1..16 cycles")
        # Save only visited low-score rows, not the full vocabulary of every
        # speculative branch. The ordinary path performs no additional copies.
        audit=bool(getattr(a,"audit_logits",False))
        self.limit=min(m*self.cycles,256 if audit else 8)
        self.reg=g.bytes(6*4)
        self.low=g.bytes(self.limit*2*4)
        self.saved=g.bytes(self.limit*128000*2)
        self.low_rows=g.view(self.low,np.uint32,(self.limit,2))
        self.saved_rows=g.view(self.saved,np.uint16,(self.limit,128000))
        self.out=g.bytes(4096*4)
        self.cnt=g.bytes(4096*4)
        self.log=g.bytes(4096*4*m*4 if self.trace else 4)
        self.regs=g.view(self.reg,np.uint32)
        self.outputs=g.view(self.out,np.uint32)
        self.counts=g.view(self.cnt,np.uint32)
        if self.trace:self.records=g.view(self.log,np.int32,(4096,4,m))
        g.mark("advance")
        code=metal("advance")
        extra="";arg=[]
        if v.device.history is not None:
            extra=",uint* History";arg.append(v.device.history)
            code=code.replace("n++;","n++; History[CTL[0]+n]=last;")
        g.add("advance","uint* CTL,uint TOKENS,int PARENTS,uint PRED,float HIGH,uint* REG,uint* OUT,uint* COUNTS,uint* LOG,uint* LOW"+extra,
              code,[v.ctl,v.ids,v.device.parents,v.top,v.high,self.reg,self.out,self.cnt,self.log,self.low]+arg,32,32,M=m,TRACE=self.trace,AUDIT=audit,LIMIT=self.limit)
        g.add("save_low","uint REG,uint LOW,T A,T* SAVED",metal("save_low"),
              [self.reg,self.low,v.logits,self.saved],m*256,256,LIMIT=self.limit)
    def low_agrees(self,num):
        if num>self.limit:return False
        import mlx.core as mx
        from engine import greedy
        # Use the exact same normalized scores as mlx_lm.generate_step.
        logits=mx.array(self.saved_rows[:num]).view(mx.bfloat16)
        return greedy(logits).tolist()==self.outputs[self.low_rows[:num,1]].tolist()
    def run(self,engine,prompt,first,cap,start,ttft,tools=None):
        v=self.v
        n=1
        self.regs[:]=[n,cap,0,int(first==124900),0,0]
        checked=0
        self.outputs[0]=first
        if v.device.history is not None:
            v.device.history_cpu[:len(prompt)+1]=prompt+[first]
        v.prepare(first,len(prompt),[])
        gpu_ms=[];dispatches=[];wall_ms=[]
        policy=getattr(engine.a,"guide","none")
        chain=policy in ("chain","records","series")
        if chain:v.chain_cpu.fill(0)
        guide=pattern=None
        series=None
        if policy=="series" and not tools:
            from series import Series
            series=Series(engine.tok)
            series.extend([first])
        skips={}
        skipped_submitted=0
        controller=None
        if getattr(engine.a,"elastic",None):
            from elastic import Controller
            controller=Controller(v,engine.a.elastic)
        if policy=="both" or (policy in ("schema","pattern","chain","records","series") and tools):
            from lookup import RequestGuide
            guide=RequestGuide(prompt,tools,engine.tok,
                               threshold=getattr(engine.a,"min_match",32) if policy=="both" else 0)
            guide.history.extend([first])
            if policy in ("records","series"):
                from records_guide import RecordPattern
                pattern=RecordPattern(engine.tok,tools,prompt)
            elif policy in ("pattern","chain"):
                from call_pattern import CallPattern
                pattern=CallPattern(engine.tok,tools,prompt,lookahead=chain)
        while n<cap and not self.regs[3]:
            before=clock()
            # End of a request is never timed using speculative over-generation.
            # If EOS appears unexpectedly, advance discards remaining iterations
            # in the submission. Their full cost is still charged to the request.
            start_step=int(self.regs[2])
            width=controller.choose(cap-n) if controller else v.m
            if controller and pattern and engine.a.elastic!="small" and cap-n>=12:
                if len(pattern.propose(guide.history,15))==15:width=16
            reps=1 if n==1 else min(self.cycles,max(1,(cap-n)//width))
            tail,source=guide.propose(width-1) if guide else (None,None)
            if series and cap-n>=width:
                # Limit this path to one tested block. Refresh the pattern
                # from newly committed tokens before making further guesses.
                candidate=series.propose(width-1)
                if candidate:tail,source=candidate,"series"
            if pattern:
                plan=pattern.propose(guide.history,(reps if chain else 1)*width-1)
                if len(plan)>=width-1:tail,source=plan,"pattern"
            graph=v.small if controller and width==8 else v.g
            if chain and source and n>1 and reps>1 and len(tail)+1>=2*width:
                reps=min(reps,(len(tail)+1)//width)
                count=reps*width-1
                v.chain_cpu[1]=v.controls[0]
                v.chain_cpu[2:2+count]=tail[:count]
                v.chain_cpu[0]=1
                try:
                    gpu=graph.without_drafter(reps,chain=True)
                finally:
                    v.chain_cpu[0]=0
                skipped_submitted+=reps
                for idx in range(start_step,int(self.regs[2])):skips[idx]="chain"
            elif source:
                # The target and advance run even if we bypass all five draft
                # layers. Keep the taps and the draft's context up to date.
                reps=1
                parents=list(range(-1,v.m-1))
                v.inputs[:]=[int(v.controls[3])]+tail[:width-1]+[0]*(v.m-width)
                v.device.parents_cpu[:]=parents
                v.set_paths(parents,int(v.controls[0]))
                skips[int(self.regs[2])]=source
                skipped_submitted+=1
                gpu=graph.run("embed") if n==1 else graph.without_drafter()
            else:
                if guide and tools and guide.history.last.get(125019):
                    last=guide.history.last[125019][-1]
                    closed=guide.history.last.get(125020)
                    if last>=len(prompt) and (pattern or not closed or closed[-1]<last):reps=1
                gpu=graph.run("draft_block" if n==1 else 0,reps=reps)
            end=int(self.regs[0])
            if controller:controller.record(width,start_step,int(self.regs[2]),self.counts)
            if self.regs[4]:
                rows=int(self.regs[4])
                if not self.low_agrees(rows):
                    return self.fallback(engine,prompt,first,cap,n,start,ttft)
                checked+=rows
                self.regs[4:6]=0
            if end<=n or end>cap:raise RuntimeError("Device control made invalid progress")
            if guide:guide.history.extend(self.outputs[n:end].tolist())
            if series:
                if source=="series" and end-n<width:series.rejected=True
                series.extend(self.outputs[n:end].tolist())
            if engine.on_tokens:engine.on_tokens(self.outputs[n:end].tolist())
            if v.device.adaptive:v.device.adaptive.update(self.outputs[n:end].tolist())
            n=end
            gpu_ms.append(gpu)
            dispatches.append(reps)
            wall_ms.append((clock()-before)*1000)
        ids=self.outputs[:n].tolist()
        total=clock()-start
        steps=int(self.regs[2])
        counts=self.counts[:steps].tolist()
        if sum(counts)!=n-1:raise RuntimeError("Inconsistent device accept count")
        sources={}
        for i,k in enumerate(counts):
            part=sources.setdefault(skips.get(i,engine.a.draft+"_auto"),[0,0])
            part[0]+=1;part[1]+=k
        trace=[]
        if self.trace:
            pos=len(prompt)
            for log,k in zip(self.records,counts):
                trace.append(dict(src=skips.get(len(trace),"df_auto"),pos=pos,ids=log[0].tolist(),parents=log[1].tolist(),
                                  pred=log[2].tolist(),accepted=log[3,:k].tolist()))
                pos+=k
        info=dict(passes=steps,accepted_mean=(n-1)/max(1,steps),accepted=counts,
                  sources=sources,verified_rows=steps*v.m,trace=trace,
                  submitted_without_draft=skipped_submitted,
                  native_bytes=engine.alloc,shared_weight_bytes=v.shared_bytes,
                  gpu_ms=gpu_ms,submission_ms=wall_ms,cycles_submitted=dispatches,
                  cycles_excess=sum(dispatches)-steps,normalized_rows=checked,conservative_fallback=False,
                  dynamic_additions=v.device.adaptive.writes if v.device.adaptive else 0)
        if controller:
            info["submission_width"]=controller.widths
            info["verified_rows"]=sum(a*b for a,b in zip(dispatches,controller.widths))-info["cycles_excess"]*controller.widths[-1]
        return ids,ttft,total,info
    def fallback(self,engine,prompt,first,cap,sent,start,ttft):
        # When BF16 score rounding could change a tie, restart from the real prompt
        # with the stock model. No partial result from this submission was sent.
        import mlx.core as mx
        from mlx_lm.generate import generate_step,generation_stream
        packed=getattr(engine.a,"prefill_packed",None)
        if packed:
            # Reconstruct the original Q4 layout and force MLX projections
            # for the independent conservative retry as well.
            from shared_weights import set_prefill
            set_prefill(engine.lm,None)
        ids=[]
        gen=None
        try:
            gen=generate_step(mx.array(prompt),engine.lm,max_tokens=cap,prefill_step_size=2048)
            for y,_ in gen:
                if len(ids)<sent:
                    if int(y)!=int(self.outputs[len(ids)]):
                        raise RuntimeError("Confirmed prefix changed in fallback")
                elif engine.on_tokens:
                    engine.on_tokens([int(y)])
                ids.append(int(y))
                if y==124900 or len(ids)==cap:break
            if len(ids)<sent:raise RuntimeError("Confirmed prefix longer than fallback")
            total=clock()-start
        finally:
            try:
                if gen is not None:gen.close()
                mx.synchronize(generation_stream)
                mx.synchronize()
            finally:
                if packed:set_prefill(engine.lm,packed)
        return ids,ttft,total,dict(conservative_fallback=True,native_bytes=engine.alloc,
            device_steps_before_fallback=int(self.regs[2]),sources={"recomputed":[len(ids)-1,len(ids)-1]})
