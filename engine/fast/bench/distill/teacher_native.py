"""Read actual accepted native rows and the unmodified MLX prefill states."""
import os
from types import SimpleNamespace
import numpy as np


TAP_LAYERS=(2,6,10,18,22)
VOCAB=128000
EOS=124900


def bf(bits):
    return (np.asarray(bits,dtype=np.uint32)<<16).view(np.float32)


def ranked(row,winner,k):
    """BF16 raw top-k, ties by ID, with the generator's winner first.

    A positive BF16 number sorts as its signed int16 bit pattern. For a
    nonpositive kth value use all float32 values instead. The winning
    generator ID is authoritative for a rounded log-softmax tie.
    """
    signed=row.view(np.int16)
    pivot=np.partition(signed,len(row)-k)[-k]
    if pivot>0:
        use=signed
    else:
        use=bf(row)
        pivot=np.partition(use,len(row)-k)[-k]
    higher=np.flatnonzero(use>pivot)
    tied=np.flatnonzero(use==pivot)
    chosen=np.concatenate([higher,tied[:k-len(higher)]])
    if len(chosen)!=k:
        raise ValueError("Invalid BF16 ranking")
    values=bf(row[chosen])
    chosen=chosen[np.lexsort((chosen,-values))]
    changed=int(chosen[0]!=winner)
    if changed:
        chosen=np.concatenate([[winner],chosen[chosen!=winner][:k-1]])
    return chosen.astype(np.int32),row[chosen],changed


class NativeTeacher:
    def __init__(self,k,mode):
        import native
        from metal_graph import bits
        from drafter import TAPS
        if tuple(TAPS)!=TAP_LAYERS:
            raise ValueError("Unexpected DFlash2 taps")
        self.native=native
        self.bits=bits
        self.k=k
        a=SimpleNamespace(model=os.environ["TARGET"],engine="native",limit_draft=0,
            draft="df",block=8,tree=7,k=16,pad=True,temp=1.15,mode=mode,cycles=0,
            vocab=65536,mass=.4,correction=.6,vocab_policy="ru",draft_layout="tile",
            compact=True,slots=0,demand=0,strict=(mode=="foldz1"),
            device_draft=True,icb=False,trace=False,profile=False,screen=None,peer=0.)
        self.execute,self.tok,self.reset,_=native.make_native(a)
        self.engine=self.execute.__self__
        self.v=v=self.engine.v
        if self.engine.on_tokens or v.advance or v.screen:
            raise ValueError("A full, unconstrained, serial target graph is required")
        self.scores=v.g.view(v.logits,np.uint16,(8,VOCAB))
        self.features=v.features.reshape(8,5,2048)

    def prompt(self,text):
        # Freeze the no-thinking chat framing used for all 523 original
        # training and validation records, independent of the Jinja revision.
        x=("<|startoftext|><|im_start|>user\n"+text+
           "<|im_end|>\n<|im_start|>assistant\n<think></think>")
        return self.tok.encode(x,add_special_tokens=False)

    def prefill(self,*args,**kw):
        first,ctx,taps=self.original_prefill(*args,**kw)
        if len(taps)!=5:
            raise ValueError("Missing MLX prefix taps")
        for j,layer in enumerate(taps):
            raw=self.bits(layer)
            if raw.shape!=(1,self.p,2048) or raw.dtype!=np.uint16:
                raise ValueError(("Expected BF16 prefix",j,raw.shape,raw.dtype))
            self.states[:self.p,j,:]=raw[0]
        self.first=int(first)
        return first,ctx,taps

    def committed(self,words):
        # NativeEngine calls us once for the prefill winner and once after
        # each actual greedy_path decision. Never store rejected siblings.
        if not self.output:
            if list(words)!=[self.first]:
                raise ValueError("Unexpected prefill output")
            self.output.append(self.first)
            return
        v=self.v
        parent=v.device.parents_cpu
        verified=None
        if float(v.maxima.min())<=8.:
            verified=v.predictions()
        row=0
        for j,word in enumerate(words):
            if j:
                child=np.flatnonzero((parent==row)&(v.inputs==self.output[-1]))
                if len(child)!=1:
                    raise ValueError("Confirmed target path was not unique")
                row=int(child[0])
            r=len(self.output)-1
            t=self.p+r
            if int(v.inputs[row])!=self.output[-1] or int(v.positions[row])!=t:
                raise ValueError(("Anchor mismatch",t,row))
            exact=verified[row] if verified is not None else v.answers[row]
            if int(exact)!=int(word):
                raise ValueError("A non-greedy output was encountered")
            self.states[t]=self.features[row]
            ids,scores,changed=ranked(self.scores[row],int(word),self.k)
            self.ids[r]=ids
            self.logits[r]=scores
            self.ties+=changed
            self.output.append(int(word))

    def generate(self,prompt,cap):
        self.p=len(prompt)
        self.output=[]
        self.first=None
        self.ties=0
        self.states=np.empty((self.p+cap-1,5,2048),np.uint16)
        self.ids=np.empty((cap-1,self.k),np.int32)
        self.logits=np.empty((cap-1,self.k),np.uint16)
        self.reset()
        self.original_prefill=self.native.prefill
        self.native.prefill=self.prefill
        self.engine.on_tokens=self.committed
        try:
            ids,_,_,info=self.execute({"tokens":prompt},cap)
        finally:
            self.engine.on_tokens=None
            self.native.prefill=self.original_prefill
        if ids!=self.output or len(ids)-1!=sum(info["accepted"]):
            raise ValueError("Accepted rows differ from the assembled answer")
        n=len(ids)
        item=dict(version=np.int32(1),prompt_len=np.int32(self.p),output_len=np.int32(n),
                  tokens=np.asarray(prompt+ids,np.int32),taps=self.states[:self.p+n-1],
                  top_ids=self.ids[:n-1],top_bits=self.logits[:n-1])
        stat=dict(passes=int(info["passes"]),rounded_ties=self.ties,eos=(ids[-1]==EOS))
        del self.states,self.ids,self.logits,self.output
        return item,stat
