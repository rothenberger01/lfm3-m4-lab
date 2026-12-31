"""Single-owner prefill arena. Use only with one sequential stream.

Keep a single appendable full-attention store, checkpoint the small recurrent
states separately, and stage only the newly written suffix. Any reuse requires
exact prefix identity. No device buffer is read beyond its logical length.
"""
import mlx.core as mx
from mlx_lm.models.cache import KVCache,RotatingKVCache
from stream import Stream,BLOCK,create_attention_mask,Context,TAPS,chunk,stage,clone
from slices import source_size,pieces
from draftwindow import Taps
class Flat(KVCache):
    def __init__(self,plane=None):
        super().__init__()
        self.reservation=0
        self.plane=plane
        if plane is not None:self.keys,self.values=plane[0]
    def room(self,at,end):
        assert 0<=at<=self.offset and end>=at
        self.offset=at
        self.reservation=(end+BLOCK-1)//BLOCK*BLOCK
        if self.plane is not None:
            assert self.keys.shape[2]>=self.reservation and self.values.shape[2]>=self.reservation
            return
        if self.keys is None or self.keys.shape[2]<self.reservation:
            def extend(x):
                z=mx.zeros((1,4,self.reservation-at,128),dtype=mx.bfloat16)
                if not at:return z
                return mx.concatenate((x[:,:,:at],z),axis=2)
            self.keys=extend(self.keys)
            self.values=extend(self.values)
    def update_and_fetch(self,keys,values):
        assert keys.shape==values.shape and keys.shape[:2]==(1,4) and keys.shape[-1]==128
        assert keys.dtype==values.dtype==mx.bfloat16
        start=self.offset
        self.offset+=keys.shape[2]
        assert self.offset<=self.reservation
        if self.plane is not None:
            from directkv import append
            append(self.plane[1],start,self.offset,keys,values)
            return self.keys_and_values()
        self.keys[:,:,start:self.offset,:]=keys
        self.values[:,:,start:self.offset,:]=values
        return self.keys_and_values()
def small(x):
    if type(x)is Flat:return x
    if type(x)is not RotatingKVCache:return clone(x)
    assert x.max_size==256 and x.keep==0 and x.offset>=128 and x._idx==x.keys.shape[2]
    data=[mx.contiguous(t[:,:,-256:,:])for t in (x.keys,x.values)]
    return RotatingKVCache.from_state((*data,x.offset,0,256,min(256,x.offset)))
def freeze(cache):
    a=[small(c)for c in cache]
    mx.eval([c.state for c in a if type(c)is not Flat])
    return a
class Arena(Stream):
    def __init__(self,q,grain=32,anchor=None,ladder=False,shared=False,early=False,unaligned=False):
        if early:assert grain==32
        self.early_prefix=early
        self.unaligned=unaligned
        assert q.v.proposer==(1024,64)
        self.ladder=ladder
        self.owner=None
        if shared:
            from directkv import Owner
            self.owner=Owner(q.v)
        super().__init__(q,grain=grain,backup=True,anchor=anchor)
    def clear(self):
        self.rungs={}
        super().clear()
    def finish(self,prompt):
        if not self.dual:raise ValueError("Arena requires both the target and a bounded draft")
        self.q.v.fragment=True
        self.q.v.by_head=False
        self.q.v.direct_kv=bool(self.owner and len(prompt)>(160 if self.early_prefix else BLOCK))
        try:return super().finish(prompt)
        finally:
            self.q.v.fragment=False
            self.q.v.by_head=False
            self.q.v.direct_kv=False
    def find(self,prompt,aligned,profile):
        if not self.snapshot:return 0,None,"empty"
        ids,cache,_,prev=self.snapshot
        common=next((i for i,(a,b) in enumerate(zip(ids,prompt)) if a!=b),min(len(ids),len(prompt)))
        valid=prev is None or (profile==prev and (len(ids)==aligned or self.early_prefix))
        if len(ids)<=common and len(ids)<=aligned and valid:
            return len(ids),cache,"primary"
        if self.backup:
            a,b,_,p=self.backup
            if len(a)<=min(common,aligned):
                assert p is None and self.draft_backup[0]==len(a)
                self.snapshot,self.draft_snapshot=self.backup,self.draft_backup
                return len(a),b,"previous"
        # At an older boundary only the first 64 draft rows survive. Leave
        # a whole block before the subsequent draft checkpoint, so all
        # remaining live rows can be projected from recomputed target taps.
        lower=(profile[0] if profile else aligned)-BLOCK
        k=max((k for k in self.rungs if k<=min(lower,common)),default=0)
        if k:
            candidate=self.rungs[k]
            saved=self.draft_snapshot[1][0]
            assert saved[:2]==(0,64)
            self.draft_snapshot=(k,[saved])
            self.snapshot=(ids[:k],candidate,None,None)
            return k,candidate,"earlier"
        return 0,None,"miss"
    def compute(self,prompt):
        q=self.q;h=q.lm.model;pos=len(prompt)-1
        aligned,profile=self.point(pos,True)
        backup=profile[0] if profile else 0
        ready,prev,hit=self.find(prompt,aligned,profile)
        if not ready:
            self.clear()
            cache=[Flat(self.owner.planes[i] if self.owner else None) if type(x)is KVCache else x
                   for x,(_,i)in zip(q.lm.make_cache(),q.v.kinds,strict=True)]
        else:
            assert prev and self.draft_snapshot[0]==ready
            cache=[x if type(x)is Flat else small(x) if type(x)is RotatingKVCache and x.offset<256 else clone(x) for x in prev]
            self.rungs={k:v for k,v in self.rungs.items()if k<=ready}
        for c in cache:
            if type(c)is Flat:c.room(ready,pos)
        taps=[[] for _ in TAPS]
        joint=Taps(len(prompt),aligned,ready,*q.v.proposer,backup)
        self.step.update(reused=ready,saved=aligned,draft_reused=ready,backup=backup,hit=hit,
            target_staged_bytes=(pos-ready)*6*2048)
        if self.owner:
            self.step.update(direct_kv=True,shared_kv_bytes=q.v.cap*6*2048,duplicate_kv_bytes=0)
        def feed(i,j):
            # The original first block begins its attention reduction at
            # absolute 0. If we split at 32*k, keep 256 physical rows rather
            # than 255. The extra first row remains causally masked. The next
            # real key now has the same lane index as in an unsplit block.
            adjust=self.early_prefix and not self.unaligned and 0<i<BLOCK
            if adjust:
                assert i%32==0
                for c in cache:
                    if type(c)is RotatingKVCache:c.max_size=257
            z=h.embed_tokens(mx.array([prompt[i:j]]))
            masks=dict(conv=None,full_attention=create_attention_mask(z,cache[h.fa_idx]),
                       sliding_attention=create_attention_mask(z,cache[h.swa_idx],window_size=256))
            whole=min(BLOCK,pos-i//BLOCK*BLOCK)
            with source_size(whole,j-i):chunk(h,z,cache,masks,taps,self.flags)
            if adjust:
                for c in cache:
                    if type(c)is RotatingKVCache:c.max_size=256
            mx.eval([c.state for c in cache],taps)
            joint.add(i,j-i,[x[0]for x in taps])
            for col in taps:col.clear()
        early=prev if ready==backup else None
        for i,j in pieces(ready,aligned):
            feed(i,j)
            if j==backup or (self.ladder and j%BLOCK==0):
                sealed=freeze(cache)
                if j==backup:early=sealed
                if self.ladder and j%BLOCK==0:self.rungs[j]=sealed
        if aligned>ready:
            self.snapshot=(tuple(prompt[:aligned]),self.rungs.get(aligned)or freeze(cache),None,profile)
        if not backup:self.backup=None
        elif early is not None:self.backup=(tuple(prompt[:backup]),early,None,None)
        else:assert self.backup and len(self.backup[0])==backup
        if pos>aligned:feed(aligned,pos)
        ctx=Context()
        ctx.origin=pos-min(256,cache[h.swa_idx]._idx)
        for l,c in zip(h.layers,cache,strict=True):
            if l.layer_type=="conv":ctx.append(c[0])
            elif l.layer_type=="sliding_attention":
                # A final one-token suffix uses the in-place rotating cache.
                # Its write pointer can be at 1 even when storage holds 256.
                ctx.append(tuple(c._temporal_order(t)[:,:,-256:,:]for t in (c.keys,c.values)))
            else:
                assert type(c)is Flat and c.offset==pos
                if self.owner:
                    assert c.plane is not None
                    ctx.append(())
                else:ctx.append((c.keys[:,:,ready:pos],c.values[:,:,ready:pos]))
        # A 256K input would allocate a second 3 GiB slab if all heads
        # were made contiguous at once. A single head is already contiguous.
        q.v.by_head=not self.owner and pos-ready>=65536
        if q.v.by_head:mx.eval(ctx)
        else:stage(ctx,[])
        self.step["headwise_transfer"]=q.v.by_head
        self.step.update(boundaries=len(self.rungs),boundary_upper_bytes=len(self.rungs)*(5*256*2048+13*6*2048*2))
        return ctx,joint
