"""One autoregressive stream. Two Metal command lists share *all* buffers.

The large list is the ordinary 16-position verifier. The second list changes
only the row count of independent operations. CTL, draft context, cache strides
and all weight addresses retain their 16-position geometry. This permits a
16 -> 8 transition immediately following a 16-token acceptance. No copy or
new model allocation is needed in either direction.
"""
from types import SimpleNamespace
from burst_graph import add_burst


def subst(s,pat,to):
    if s.count(pat)!=1:raise ValueError("Stale specialization: "+pat)
    return s.replace(pat,to)


def narrow(v,a):
    if not (v.m==a.block==16 and a.tree==15 and a.pad and a.draft=="df" and
            a.draft_layout=="tile" and a.cycles and v.mode.startswith("duet") and
            a.device_draft and a.compact and not a.reuse and not a.icb and not a.screen):
        raise ValueError("Elastic execution requires a padded DFlash2 tile graph, tree 15, compact duet, device cycles")
    old=v.g
    g=old.mirror()
    g.sources=old.sources.copy()
    g.launches=[]
    owner=SimpleNamespace(g=g,m=8,fold_xp=v.duet_xp,sums=v.duet_sums,fold_mask=v.duet_mask)
    pair=None
    proj=0
    for i,(name,w,h,t,b) in enumerate(old.launches):
        src=old.sources[name]
        if i<old.names['draft_block']:
            # Context always includes all confirmed rows of the prior block.
            # This also updates every FC/KV entry for a long structural hint.
            pass
        elif i<old.names['embed']:
            if name in ('dtokens','dnorm','dpre','dswi','dres'):w//=2
            elif name.startswith('d_pack_') or name=='topic_draft':
                big=15 if i>=old.names['draft_head'] else 16
                src=subst(src,f"constexpr int M={big};",f"constexpr int M={big-8};")
            elif name=='dqkv':src=subst(src,"constexpr int WIDTH=16;","constexpr int WIDTH=8;")
            elif name=='datt':h//=2
            elif name in ('dtop','dmerge','dlattice'):h=7
            elif name=='dexpand':
                src=subst(src,"constexpr int N=15;","constexpr int N=7;")
                src=subst(src,"constexpr int M=15;","constexpr int M=7;")
                src=subst(src,"uint base=lane*(N+2);","uint base=lane*17;")
            elif name=='prior_vote':
                src=subst(src,"constexpr int N=15;","constexpr int N=7;")
            elif name!='topic_rank':raise ValueError("Unrecognized draft command "+name)
        elif name.startswith('sigma_duet'):
            pair=b
            continue
        elif name.startswith('q_duet'):
            if pair is None or list(pair[1:])!=list(b[1:4]):raise AssertionError("Mismatched X")
            n,k,gate,style=map(int,name.rsplit('_',4)[1:])
            if style<4:raise ValueError('Requires 16-column layout')
            matrix=(SimpleNamespace(shape=(n,k//8)),)
            add_burst(owner,matrix,pair[0],b[-1],bool(gate),variant=2,packed=b[0])
            pair=None
            proj+=1
            continue
        elif name in ('embed','residual','residual_tap','prepare_fa','prepare_sw'):w//=2
        elif name in ('attention_sw','attention_fa','tree7'):h//=2
        elif name=='maximum':
            # Mark stale rows as unavailable to the next peer vote and topic
            # score. The MAX_FLOAT sentinel gives a very negative gap.
            src=subst(src,"float best=-INFINITY;",r"""
if(row>=8u){
    if(!t){OUT[row]=0xffffffffu;HIGH[row]=3.402823466e38f;}
    return;
}
float best=-INFINITY;""")
        elif name=='advance':
            # Preserve M=16 for trace and output strides. No sibling in the
            # unverified part of the work space is ever considered.
            src=subst(src,"i<M && seen<limit","i<8u && seen<limit")
            src=subst(src,"j=row+1;j<M","j=row+1;j<8u")
        elif name!='save_low':raise ValueError("Unrecognized target command "+name)
        if src!=old.sources[name]:
            tag=name+"_m8"
            g.sources[tag]=subst(src,"void "+name+"(","void "+tag+"(")
            name=tag
        g.launches.append((name,w,h,t,b))
    if len(g.launches)!=len(old.launches) or proj!=97:
        raise ValueError("Unexpected hybrid graph")
    names={x[0] for x in g.launches}
    g.sources={k:v for k,v in g.sources.items() if k in names}
    g.compile()
    return g


class Controller:
    def __init__(self,v,policy):
        self.large=v.g
        self.small=v.small
        self.v=v
        self.policy=policy
        self.widths=[]
        self.index=0
        self.sum=0
        self.run=0
        self.history=[]

    def choose(self,remaining):
        p=self.policy
        if p=="alternate":return 16 if len(self.widths)%2 else 8
        if p=="small" or remaining<10:return 8
        if p=="large":return 16
        if p=="calls":return 8
        old=self.history[-3:]
        if p=="streak":
            return 16 if self.run>=2 or (old and old[-1]>=10) else 8
        if p=="last":return 16 if old and old[-1]>=7 else 8
        if p=="smooth":return 16 if len(old)>=2 and sum(old)>=6.25*len(old) else 8
        raise ValueError(p)

    def record(self,width,start,end,counts):
        entries=counts[start:end].tolist()
        self.widths.append(width)
        self.history.extend(entries)
        for n in entries:self.run=self.run+1 if n>=7 else 0
