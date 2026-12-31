"""Fixed-cost dynamic programming over verifier widths. No task label or answer input.
Each action is a complete, causally verified pass. Objective is wall time for
an available candidate prefix, with optional independent continuation risk.
"""
import math
class Optimal:
    def __init__(self,cost,quick=14.2,move=1,switch=.55,limit=4095,probability=1.0):
        self.cost={int(w):float(t) for w,t in cost.items()}
        assert self.cost and all(type(w)==int and w>0 and math.isfinite(v)and v>0 for w,v in self.cost.items())
        assert min(self.cost)<=17 and max(self.cost)<=128 and 0<probability<=1 and min(move,switch)>=0 and quick>0
        self.switch=switch;self.move=move;self.quick=quick
        self.starts=(0,*sorted(self.cost))
        # For the deployed deterministic policy all Bellman comparisons
        # operate on integer nanosecond ticks. Fractional risk is experimental.
        self.ticks=1000000 if probability==1 else 1
        prices={w:max(1,round(t*self.ticks))for w,t in self.cost.items()}if self.ticks>1 else self.cost
        penalty=round(switch*self.ticks)if self.ticks>1 else switch
        self.table=[{w:(0,0) for w in self.starts}]
        for i in range(1,limit+1):
            # The pinned KV allocation reserves only 16 extra positions.
            # Even at a full context the final pass must fit in that slack.
            values={w:t+(1 if self.ticks>1 else probability**min(i,w))*self.table[max(0,i-w)][w][0]for w,t in prices.items() if w<=i+16}
            # Same-repetition cost for all changing widths. For each previous
            # width we need just the global best and the stay-put alternative.
            best=min(values,key=lambda w:(values[w],-w))
            row={0:(values[best],best)}
            for old in self.cost:
                x=values[best]+(penalty if best!=old else 0)
                row[old]=(values[old],old)if values.get(old,math.inf)<=x else(x,best)
            self.table.append(row)
    def cover(self,n,old=0):
        if n<0 or n>=len(self.table) or old not in self.table[0]:raise ValueError("Invalid width or remaining length")
        value,w=self.table[n][old]
        return value/self.ticks,w
    def gain(self,n):
        return ((n+7)//8)*self.quick-self.cover(n)[0]-self.move
    def route(self,n,old=0):
        path=[]
        while n>0:
            w=self.cover(n,old)[1];path.append(w);old=w;n-=w
        return path
