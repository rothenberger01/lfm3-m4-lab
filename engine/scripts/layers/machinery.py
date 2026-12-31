"""Serial graph variants sharing the stock M8 buffers. Never change the archived graph."""
import re,sys,os,math,random,statistics
from collections import Counter,defaultdict
from pathlib import Path
from setup_model import LAB,WORK,SCRATCH,DATA,FAST,np,digest,json


from process_metrics import memory,state
KEYS=("w13","w2","w1","conv","att")
HERE=Path(__file__).resolve().parent
def fork(base):
    g=base.mirror()
    g.sizes=base.sizes.copy()
    g.launches=[];g.names={};g.sources={};g.dispatched=0;g.source=None
    g.aux={}
    return g
def ensure(g,slot,size):
    if slot not in g.aux:g.aux[slot]=g.bytes(size)
    b=g.aux[slot]
    assert g.sizes[b]>=size
    return b
def add(g,line,source,new=None):
    old,width,height,t,b=line
    if new:
        assert source.count("void "+old+"(")==1
        source=source.replace("void "+old+"(","void "+new+"(")
    name=new or old
    assert g.sources.setdefault(name,source)==source,name
    assert width%t==0 and len(b)<=24
    g.launches.append((name,width,height,t,list(b)))
