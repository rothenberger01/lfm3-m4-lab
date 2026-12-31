"""Counterbalance attention and proposer lookback with identical full storage.
Does not time initial reading. Use longbench.py to time the compact physical ring."""


import argparse,time,json,random
def graphs(b,cap,grid,cut=64):
    from machinery import fork,add
    from shared import add as split
    from ring import V2,one
    ori=(V2/"attention_long.metal").read_text()
    ans={}
    for tag,(tile,history) in grid.items():
        if not tile and not history:
            ans[tag]=b;continue
        g=fork(b)
        offsets={}
        hits=0
        for i,line in enumerate(b.launches):
            offsets[i]=len(g.launches)
            name=line[0]
            src=b.sources[name]
            if name=="attention_fa" and tile:
                split(g,ori,line[-1],cap,tile)
                hits+=1
                continue
            if name=="datt" and history:
                src=one(src,"for(uint src=sg;src<logical_len;src+=32){",f"""
const uint omit=prefix>{cut+history}u?prefix-{cut+history}u:0u;
for(uint a=sg;a<logical_len-omit;a+=32){{
    const uint src=a<{cut}u?a:a+omit;""")
            add(g,line,src)
        offsets[len(b.launches)]=len(g.launches)
        g.names={k:offsets[v]for k,v in b.names.items()}
        assert hits==(6 if tile else 0)
        assert not history or ("const uint omit=" in g.sources["datt"])
        g.compile()
        ans[tag]=g
    return ans
