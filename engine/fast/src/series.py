"""Short arithmetic and repeated spans in the *current output* only.

The predictor never reads input messages, previous requests or a list of
answers. The first token is already known. Every returned item is a proposal
to the ordinary target verifier. After a rejected proposal we can try again
only after another launch with DFlash.
"""
from collections import defaultdict
from functools import lru_cache


class Series:
    def __init__(self,tokenizer,*,min_span=7,tail=4,min_evidence=2):
        # LFM3 byte-BPE contains a separate token for each sequence of
        # 1..3 decimal digits incl. leading zeros. Use the tokenizer as the
        # authority on both directions. Unknown formats are ordinary tokens.
        self.min_span=min_span
        if not 2<=tail<=12 or min_evidence<2:raise ValueError("Invalid pattern size")
        self.tail=tail
        self.n=min_evidence
        self.tokens=[]
        self.values=[]
        self.shape=[]
        self.offsets=defaultdict(list)
        self.rejected=False
        @lru_cache(maxsize=4096)
        def read(t):
            if hasattr(tokenizer,"convert_ids_to_tokens"):
                s=tokenizer.convert_ids_to_tokens(t)
            elif hasattr(tokenizer,"id_to_token"):
                s=tokenizer.id_to_token(t)
            else:return None
            if isinstance(s,str) and len(s)<=3 and s and s.isascii() and s.isdigit():
                return int(s),len(s)
            return None
        @lru_cache(maxsize=256)
        def token(value,width):
            if value<0 or value>999:return None
            s=str(value).zfill(width)
            if hasattr(tokenizer,"convert_tokens_to_ids"):
                t=tokenizer.convert_tokens_to_ids(s)
            elif hasattr(tokenizer,"token_to_id"):
                t=tokenizer.token_to_id(s)
            else:return None
            if not isinstance(t,int) or not 0<=t<128000 or read(t)!=(value,len(s)):return None
            return t
        self.read=read
        self.token=token

    def extend(self,ids):
        for item in ids:
            t=int(item)
            a=self.read(t)
            self.tokens.append(t)
            self.values.append(a)
            self.shape.append(-1 if a is not None else t)
            if len(self.shape)>=self.tail:
                self.offsets[tuple(self.shape[-self.tail:])].append(len(self.shape))

    def _predict(self,hist):
        # Hist is oldest to newest. A switched identifier or noun is a
        # boundary: do not guess arbitrary unseen words.
        h=self.tokens
        if all(h[i]==h[hist[0]] for i in hist[1:]):return h[hist[0]]
        vals=[self.values[i] for i in hist]
        if any(v is None for v in vals):return None
        a,b=vals[-2:]
        d=b[0]-a[0]
        if not d or (len(hist)==2 and abs(d)!=1):return None
        if any(y[0]-x[0]!=d for x,y in zip(vals,vals[1:])):return None
        fixed=any(len(str(v))<w for v,w in vals)
        if fixed and any(x[1]!=a[1] for x in vals):return None
        return self.token(b[0]+d,a[1] if fixed else 1)

    def periodic(self,width,period):
        # For short periods the next seven positions may cross the
        # prediction point itself. Extrapolate columns from three full
        # periods, regardless of where the boundary falls in a record.
        h=self.shape
        p=period
        if p<2 or p>64 or len(h)<3*p:return []
        if h[-3*p:-p]!=h[-2*p:] or len(set(h[-p:]))<2:return []
        plan=[]
        for i in range(-p,0):
            first=self._predict([i-2*p,i-p,i])
            if first is None or first>=124893:return []
            val=self.values[i]
            col=[first]
            if val is not None:
                now=self.read(first)
                d=now[0]-val[0]
                fixed=val[1] if any(len(str(v))<w for v,w in
                                    (self.values[i-2*p],self.values[i-p],val)) else 1
                for step in range(2,(width+p-1)//p+1):
                    col.append(self.token(val[0]+step*d,fixed))
            plan.append(col)
        result=[]
        for j in range(width):
            col=plan[j%p]
            v=col[j//p] if len(col)>1 else col[0]
            if v is None:break
            result.append(v)
        return result if len(result)>=self.min_span else []

    def propose(self,width=7):
        if self.rejected:
            self.rejected=False
            return []
        n=len(self.shape)
        if n<2*self.min_span+self.tail or width<self.min_span:return []
        h=self.shape
        key=tuple(h[-self.tail:])
        ends=self.offsets[key]
        if len(ends)>=3:
            for end in reversed(ends[-4:-1]):
                plan=self.periodic(width,n-end)
                if plan:return plan
            if n-ends[-2]<self.min_span:return []
        matches=[]
        # Rank earlier boundaries by the length of their matching suffix
        # and then by recency. A suffix treats digits as slots, never text.
        for end in ends[-17:-1]:
            if end+self.min_span>n:continue
            k=self.tail
            while k<min(end,64) and h[n-k-1]==h[end-k-1]:k+=1
            matches.append((k,end))
        if len(matches)<self.n:return []
        matches.sort(reverse=True)
        # Prefer a third witness when it supplies the same structural cue.
        count=self.n
        if len(matches)>count and matches[count][0]>=min(10,matches[count-1][0]):
            count+=1
        common=matches[count-1][0]
        pos=sorted(e for k,e in matches[:count])
        # Avoid learning bare punctuation or digit runs without a delimiter.
        if len(set(key))<2 and common<=self.tail:return []
        if common<self.tail or pos[-1]>n-self.min_span:return []
        result=[]
        for j in range(min(width,n-pos[-1])):
            t=self._predict([start+j for start in pos])
            if t is None or t>=124893:break
            result.append(t)
        if len(result)<self.min_span or len(set(result))<3:return []
        return result
