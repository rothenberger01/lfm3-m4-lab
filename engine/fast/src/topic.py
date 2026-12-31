"""Request-local dynamic vocabulary for DFlash2. The target always verifies full IDs."""
import os
from copy import copy
import numpy as np
from metal_graph import metal
import draft_gpu

# Each bucket has a disjoint column of less-frequent tokens. All candidates
# participate, but only FANOUT rows per column are read by the head.
# Read only logits from an already verified tree of the current request.
SELECT = r"""
uint j=thread_position_in_grid.x;
uint first=CORE+j;
uint chosen[FANOUT];
float best[FANOUT];
#pragma clang loop unroll(full)
for(uint b=0;b<FANOUT;b++){
    chosen[b]=first+b*STRIDE;
    best[b]=-INFINITY;
}
uint mode=uint(Config[0]);
if (mode!=0u) {
    for(uint i=first;i<POOL;i+=STRIDE) {
        uint id=Pool[i];
        float h=History[i];
        if(CTL[2]) {
            float obs=-INFINITY;
            #pragma clang loop unroll(full)
            for(uint b=0;b<M;b++) {
                uint row=(mode==2u ? CTL[10+min(b,CTL[2]-1)] : b);
                float peak=High[row];
                float gap=float(Logits[row*128000u+id])-peak;
                obs=max(obs, gap*32.f/max(8.f,peak));
            }
            h=max(h-Config[2],obs);
            if(id==CTL[3])h=0.f;
            History[i]=h;
        }
        float score=h+Config[1]*RankBias[i];
        uint pick=i;
        #pragma clang loop unroll(full)
        for(uint b=0;b<FANOUT;b++){
            bool wins=score>best[b] || (score==best[b] && pick<chosen[b]);
            float tmp=best[b];
            uint slot=chosen[b];
            if(wins){best[b]=score;chosen[b]=pick;score=tmp;pick=slot;}
        }
    }
}
#pragma clang loop unroll(full)
for(uint b=0;b<FANOUT;b++){
    Map[first+b*STRIDE]=chosen[b];
    Words[first+b*STRIDE]=Pool[chosen[b]];
}
"""


def contiguous_rows(w, order):
    """Same Q4 affine values as draft_pack, contiguous within each token."""
    raw, scale, bias = map(np.asarray, w)
    assert raw.shape == (len(order), 256) and raw.dtype == np.uint32
    assert scale.dtype == bias.dtype == np.float16 and scale.shape == (len(order), 32)
    out = np.empty((len(order), 288), np.uint32)
    for begin in range(0, len(order), 2048):
        rows = order[begin:begin+2048]
        u = raw[rows].reshape(-1,64,4)
        dst = out[begin:begin+len(rows)]
        dst[:, 0:256:4] = (u[:,:,0]&65535) | (u[:,:,2]<<16)
        dst[:, 1:256:4] = (u[:,:,0]>>16) | (u[:,:,2]&0xffff0000)
        dst[:, 2:256:4] = (u[:,:,1]&65535) | (u[:,:,3]<<16)
        dst[:, 3:256:4] = (u[:,:,1]>>16) | (u[:,:,3]&0xffff0000)
        dst[:,256:] = (scale[rows].view(np.uint16).astype(np.uint32)
                       | (bias[rows].view(np.uint16).astype(np.uint32)<<16))
    return out


def indexed_body():
    raw=metal("draft4")
    start=raw.index("        uint n=start")
    end=raw.index("    }\n    #pragma",start)
    return raw[:start]+r"""
        uint nr=Map[start+8*t+r];
        uint base=nr*288u;
        ww[t]=*(device const uint4*)(P+base+(kk>>3)+c*2u);
        half2 sb=as_type<half2>(P[base+256u+(kk>>6)+(c>>2)]);
        sc[t]=sb.x;
        off[t]=sb.y;
"""+raw[end:]


class Session:
    def __init__(self, ids, history, cfg):
        self.history=history
        self.cfg=cfg
        self.index=np.full(128000,-1,np.int32)
        self.index[ids]=np.arange(len(ids))
        self.writes=0

    def reset(self, prompt):
        # No state or cached answer is carried between requests.
        self.history.fill(-24.)
        j=self.index[prompt]
        j=j[j>=0]
        self.history[j]=-1.
        self.writes=0

    def update(self,ids):
        # Subsequent updates run inside SELECT, including in multi-cycle mode.
        pass


class TopicGraph(draft_gpu.DraftGraph):
    def plan(self,a):
        self.core=getattr(a,'core',8192)
        self.slots=a.slots
        self.pool=a.vocab
        self.fanout=getattr(a,'fanout',4)
        n=self.core+self.slots
        if not (8192 <= n <= self.pool <= 128000 and n%16==0 and self.core>=140
                and self.fanout in (1,2,4,8) and self.slots>0 and self.slots%(128*self.fanout)==0):
            raise ValueError("Bad dynamic shortlist size or fanout")
        if getattr(a,"demand",0):
            raise ValueError("Use either request logits or demand-based shortlisting")
        ids=np.asarray(self.d.ids)
        f=np.zeros(128000,np.float64)
        original=np.load(os.environ["FREQ"],allow_pickle=False)
        f[:len(original)]=original
        if getattr(a,"core_policy","ru")=="ru":
            from engine import frequencies
            ru=frequencies("ru",a.model)
            f[:len(ru)]=ru
        f[124893:125033]=np.inf
        self.order=np.argsort(-f[ids],kind="stable")
        words=ids[self.order]
        g=self.g
        self.wordlist=g.copy(words[:n])
        self.map=g.copy(np.arange(n,dtype=np.uint32))
        self.pool_ids=g.copy(words)
        rank=np.arange(len(words),dtype=np.float32)+1.
        self.prior=g.copy(-np.log(np.maximum(1.,rank/float(self.core))))
        self.mem=g.bytes(self.pool*4)
        self.options=g.copy(np.array([1.,getattr(a,"bias",2.),getattr(a,"decay",.35)],np.float32))
        smaller=copy(a)
        smaller.vocab=n
        super().plan(smaller)
        # The existing merge normally reads static token IDs. Match every
        # selected logit to the same dynamically read vocabulary row instead.
        merge=[b for name,_,_,_,b in g.launches if name=="dmerge"]
        assert len(merge)==1
        merge[0][2]=self.wordlist
        self.adaptive=Session(words,g.view(self.mem,np.float32),g.view(self.options,np.float32))

    def mm(self,w,x,y,m):
        if w is not self.d.head:
            return super().mm(w,x,y,m)
        v,g=self.v,self.g
        n=self.core+self.slots
        fmt="float" if v.screen else "T"
        g.add("topic_rank",f"uint CTL,{fmt} Logits,float High,uint Pool,float RankBias,float Config,float* History,uint* Map,uint* Words",
              SELECT,[v.ctl,v.logits,v.high,self.pool_ids,self.prior,self.options,self.mem,self.map,self.wordlist],
              self.slots//self.fanout,128,CORE=self.core,STRIDE=self.slots//self.fanout,
              FANOUT=self.fanout,POOL=self.pool,M=v.m)
        data=g.copy(contiguous_rows(w,self.order))
        g.add("topic_draft","half X,uint P,uint Map,half* Y",indexed_body(),[x,data,self.map,y],
              n//16*4*32,4*32,M=m,N=n,K=2048,SP=4,BN=16,G=64,AFFINE=True)
