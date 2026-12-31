"""A failed chain can retain its validated prefix. Only rows on the reached
path are committed. The token predicted at the last row is still unprocessed.
The draft K/V cache is caught up lazily, and only when needed."""
from transfer import Hybrid,EOS,now,greedy_path
from setup_model import np,quick
from resident24 import enter
from time import perf_counter
from metal_graph import ptr

class Carry(Hybrid):
    def __init__(self,data,light=False):
        self.resume=False
        if not light:
            super().__init__(data)
        else:
            self.quick=quick()
            self.plan=None
            self.graphs={}
            self.prices={}
    def run(self,c,mode,rep=0,*,fault=None):
        if mode=="quick" or not self.resume or not c.get("tools"):
            return super().run(c,mode,rep,fault=fault)
        origin=self.quick.finish_prompt
        self.prompt=c["tokens"]
        self.tools=c["tools"]
        self.held=None
        def save(tokens):
            t=origin(tokens)
            self.held=t[2]
            return t
        self.quick.finish_prompt=save
        try:return super().run(c,mode,rep,fault=fault)
        finally:
            del self.quick.finish_prompt
            self.held=self.tools=self.prompt=None

    def copy_prefix(self,n,ids,first_width):
        v=self.graphs[first_width]
        if getattr(v,"shared24",False):
            enter(self.quick,v,n,ids)
        else:super().copy_prefix(n,ids,first_width)

    def verify(self,ids,prompt_n,cap,hint,at,info):
        pos=prompt_n+len(ids)-1
        w=self.plan.cover(min(cap-len(ids),len(hint)-at))[1]
        first=self.graphs[w]
        if not getattr(first,"shared24",False):
            return super().verify(ids,prompt_n,cap,hint,at,info)
        q=self.quick
        assert all(getattr(v,"shared24",False)for v in self.graphs.values())
        assert all(ptr(q.v.g.g,i)==ptr(first.g.g,i)for i in (q.v.kc,q.v.vc))
        info["copy_bytes"]=13*6*2048*2
        info["kv_bytes_copied"]=0
        if not self.resume:
            complete=super().verify(ids,prompt_n,cap,hint,at,info)
            info["copy_bytes"]=13*6*2048*2
            return complete
        t=now();enter(q,first,pos,ids)
        info["copy_ms"]=now()-t
        prefix=len(ids);taps=[]
        rows=[];old=0
        info["resumed"]=False
        info["durations"]=[]
        while len(ids)<cap and ids[-1]!=EOS:
            tick=now()
            left=min(cap-len(ids),len(hint)-at)
            if left<=0:break
            w=self.plan.cover(left,old)[1];v=self.graphs[w]
            assert v.retained24 and pos+w<=v.cap
            anchor=ids[-1]
            if old and w!=old:
                last=self.graphs[old]
                # The last six chronological convolution rows are contiguous.
                # In the KV cache every accepted row is already at its final address.
                live=last.g.view(last.conv,np.uint16,(13,old+6,2048))
                v.short[:]=live[:,len(rows):len(rows)+6]
                v.origin=last.origin;rows=[]
            seq=[anchor]+(hint[at:at+w-1]+[EOS]*(w-1))[:w-1]
            parents=list(range(-1,w-1))
            v.set(seq,parents,pos,rows)
            submit=now()
            gpu=v.g.run(0 if rows else "embed")
            rows,part=greedy_path(seq,parents,v.predictions(),limit=cap-len(ids),eos=EOS)
            assert rows==list(range(len(part))) and 1<=len(rows)<=w
            ids.extend(part)
            info["suffix"].append([w,len(part)])
            info["durations"].append(dict(w=w,old=old,pos=pos,before_ms=submit-tick,gpu_ms=gpu,step_ms=now()-tick))
            pos+=len(part);old=w
            if len(ids)==cap or ids[-1]==EOS:
                if part!=hint[at:at+len(part)]:info["disagreement"]=len(ids)
                return True
            taps.append(v.features[:len(rows)].copy())
            if part!=hint[at:at+len(part)]:
                info["disagreement"]=len(ids)
                break
            at+=len(part)
        assert pos==prompt_n+len(ids)-1 and cap>len(ids)and ids[-1]!=EOS
        info["resumed"]=True;info["resume_prefix"]=len(ids)
        clock=now()
        self.catch_up(ids,prompt_n,prefix,taps,self.graphs[old],rows)
        info["catchup_ms"]=now()-clock
        self.tail(ids,cap,info)
        return True

    def catch_up(self,ids,prompt_n,initial,taps,v,rows):
        q=self.quick;u=q.v
        assert not u.device.blend and u.m==8
        if u.device.adaptive is not None:
            # The compact topic table is a draft heuristic. Start its recency
            # history from this actual confirmed context, never from a proposal.
            u.device.adaptive.reset(self.prompt+ids)
        assert u.kc==v.kc and u.vc==v.vc and u.cap==v.cap
        u.advance.regs[3]=0
        if initial==1:
            assert self.held is not None
            u.device.reset(q.d,self.held)
        else:
            # Last narrow verification already committed its target state in
            # enter(), but its draft projection had not run yet.
            assert int(u.controls[0])==prompt_n+initial-1
            u.g.run("draft_ctx","draft_block")
        current=initial
        for a in taps:
            for i in range(0,len(a),8):
                vals=a[i:i+8];count=len(vals)
                u.features[:count]=vals
                current+=count
                u.prepare(ids[current-1],prompt_n+current-1,list(range(count)))
                u.g.run("draft_ctx","draft_block")
        assert current==len(ids)
        u.origin=v.origin
        conv=v.g.view(v.conv,np.uint16,(13,v.m+6,2048))
        u.g.view(u.conv,np.uint16,(13,14,2048))[:,:6]=conv[:,len(rows):len(rows)+6]

    def tail(self,ids,cap,info):
        q=self.quick;v=q.v
        # Advance.run treats the last confirmed ID as the root. No output
        # from the unverified remainder of the candidate list is read again.
        start=perf_counter()
        if q.a.preencode:v.g.preencode(v.advance.cycles)
        try:
            extra,_,_,raw=v.advance.run(q,self.prompt+ids[:-1],ids[-1],cap-len(ids)+1,start,0.,self.tools)
        finally:
            if q.a.preencode:v.g.preencode(0)
        assert extra[0]==ids[-1] and not raw.get("conservative_fallback")
        ids.extend(extra[1:])
        for k in raw["accepted"]:info["suffix"].append([8,k])
        assert len(ids)==cap or ids[-1]==EOS
