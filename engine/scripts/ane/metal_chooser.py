"""Calibrate once from measured durations and accepted prefix lengths. No GPU dependency."""
from collections import defaultdict,Counter
from functools import lru_cache
import statistics

WIDTHS=(4,8,12,16)

class ConfirmedPrefix:
    """Online KMP. State is the length of the guessed call prefix that is
    also a suffix of the output that the target has already confirmed."""
    def __init__(self,pattern):
        assert pattern
        self.pattern=pattern
        self.fallback=[0]*len(pattern)
        self.length=0
        for i in range(1,len(pattern)):
            j=self.fallback[i-1]
            while j and pattern[j]!=pattern[i]:
                j=self.fallback[j-1]
            self.fallback[i]=j+int(pattern[j]==pattern[i])

    def accept(self,tokens):
        j=self.length
        pattern=self.pattern
        for x in tokens:
            while j and (j==len(pattern) or x!=pattern[j]):
                j=self.fallback[j-1]
            j+=int(x==pattern[j])
        self.length=j

def bucket(k,w):
    return 0 if k<=2 else 1 if k*4<3*w else 2

class Transfers:
    """One optional transfer from the optimized M8 to a verified suffix.
    All times are ms. Prices stay fixed over a run. Keep the M8 option
    if the expected advantage cannot pay for moving the prefix state.
    """
    def __init__(self,config):
        self.cost={int(w):t for w,t in config["cost"].items()}
        self.switch=config["switch"]
        self.quick=config["quick"]
        self.move=config["move"]
        assert set(self.cost)==set(WIDTHS) and min(*self.cost.values(),self.quick)>0
        assert min(self.switch,self.move)>=0
        self.table=[{old:(0.,0) for old in (0,*WIDTHS)}]

    def cover(self,n,old=0):
        assert n>=0 and old in (0,*WIDTHS)
        for i in range(len(self.table),n+1):
            def alternative(before,w):
                return (self.cost[w]+self.table[max(0,i-w)][w][0]+
                        (self.switch if before and before!=w else 0),w)
            self.table.append({a:min((alternative(a,w)for w in WIDTHS),
                    key=lambda x:(round(x[0],8),-x[1]))for a in (0,*WIDTHS)})
        return self.table[n][old]

    def gain(self,n):
        return ((n+7)//8)*self.quick-self.cover(n)[0]-self.move


class Policy:
    """No second draft pass. Use the class of the last accepted block as a signal."""
    def __init__(self,records,classes):
        grouped=defaultdict(list)
        self.events=defaultdict(list)
        for r in records:
            assert r["match"] and r["id"]in classes
            w=r["width"]
            grouped[w].append((r["total_ms"]-r["ttft_ms"])/r["passes"])
            prev=-1
            for i,k in enumerate(r["accepted"]):
                assert 1<=k<=w
                # Censor the final, possibly cap-truncated or EOS step.
                if i<len(r["accepted"])-1:
                    self.events[w,classes[r["id"]],prev].append(k)
                    self.events[w,classes[r["id"]],None].append(k)
                prev=bucket(k,w)
        self.cost={w:statistics.median(grouped[w]) for w in WIDTHS}
        self.switch=0.
        self.long_prices=None
        self.expected={}
        self.law={}
        for w in WIDTHS:
            for typ in (True,False):
                for prev in (-1,0,1,2,None):
                    xs=self.events[w,typ,prev] if prev is not None else []
                    all_x=self.events[w,typ,None]
                    local=Counter(xs)
                    pooled=Counter(all_x)
                    assert all_x
                    dist={k:(local[k]+12*count/len(all_x))/(len(xs)+12) for k,count in pooled.items()}
                    assert abs(sum(dist.values())-1)<1e-9
                    self.law[w,typ,prev]=dist
                    for rem in range(1,17):
                        self.expected[w,typ,prev,rem]=sum(min(rem,k)*p for k,p in dist.items())

    @lru_cache(maxsize=4096)
    def cover(self,n,old):
        if n<=0:return (0.,0)
        if n>600:
            # Identical recurrence filled iteratively for long user tables.
            signature=(self.switch,tuple(self.cost.items()))
            if self.long_prices!=signature:
                self.long_prices=signature
                self.long_table=[{w:(0.,0)for w in WIDTHS}]
            last=self.long_table
            for i in range(len(last),n+1):
                def value(before,w):
                    return (self.cost[w]+last[max(0,i-w)][w][0]+
                            (self.switch if before and before!=w else 0),w)
                last.append({before:min((value(before,k)for k in WIDTHS),
                    key=lambda v:(round(v[0],8),-v[1]))for before in (0,*WIDTHS)})
            return last[n][old]
        def opt(w):
            t=self.cost[w]+self.cover(max(0,n-w),w)[0]+(self.switch if old and old!=w else 0)
            return t,w
        return min(map(opt,WIDTHS),key=lambda v:(round(v[0],8),-v[1]))

    def pick(self,old,prev,remaining,typed,known):
        if known:
            return self.cover(min(known,remaining),old)[1]
        def value(w):
            change=bool(old and old!=w)
            ms=self.cost[w]+(self.switch if change else 0)
            return self.expected[w,typed,None if change else prev,min(16,remaining)]/ms
        return max(WIDTHS,key=value)

    def prepare_future(self,limit):
        """Expected time until a given token cap, ignoring earlier EOS.
        Each accepted length changes both the horizon and the state. No
        cross-width transition has been observed in the fixed runs, so use
        the pooled prior when switching instead of borrowing a false signal.
        """
        assert limit>0 and self.switch>=0
        self.table={}
        self.prepared_switch=self.switch
        self.cover.cache_clear()
        for n in range(1,limit+1):
            for typed in (True,False):
                for old in (0,*WIDTHS):
                    for b in ((0,1,2) if old else (-1,)):
                        def total(w):
                            change=bool(old and w!=old)
                            overhead=self.switch if change else 0.
                            dist=self.law[w,typed,None if change else b]
                            tail=sum(p*self.table[typed,n-k,w,bucket(k,w)][0]
                                     for k,p in dist.items() if k<n)
                            return self.cost[w]+overhead+tail,w
                        self.table[typed,n,old,b]=min(map(total,WIDTHS),key=lambda x:(round(x[0],9),x[1]!=old,x[1]))

    def lookahead(self,old,prev,remaining,typed,known):
        assert self.switch==self.prepared_switch
        if known:return self.cover(min(known,remaining),old)[1]
        return self.table[typed,remaining,old,prev][1]
