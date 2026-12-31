"""Reuse off-path target picks at their actual absolute prediction positions."""
import numpy as np

VOTE = r"""
uint i=thread_position_in_grid.x;
if(!CTL[2] || i>=N*K)return;
uint depth=i/K;
uint position=CTL[0]+depth;
bool voted=false;
#pragma clang loop unroll(full)
for(uint j=0;j<M;j++){
    voted|=Pos[j]==position && Top[j]==uint(Words[i]);
}
if(voted)Unary[i]+=Weight[0];
"""


def voted(base):
    class VotedGraph(base):
        def plan(self, a):
            super().plan(a)
            g,v=self.g,self.v
            idx=next(i for i,t in enumerate(g.launches) if t[0]=="dlattice")
            terms=g.launches[idx][-1]
            words,unary=terms[:2]
            w=g.copy(np.array([a.peer*a.temp],np.float32))
            n=a.block-1
            g.add("prior_vote","uint CTL,uint Pos,uint Top,int Words,float* Unary,float Weight",
                  VOTE,[v.ctl,v.pos,v.top,words,unary,w],((n*a.k+127)//128)*128,128,
                  N=n,K=a.k,M=v.m)
            g.launches.insert(idx,g.launches.pop())
            for label,pos in list(g.names.items()):
                if pos>=idx:g.names[label]=pos+1
    return VotedGraph
