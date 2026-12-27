"""Common task bookkeeping. The model has access only to the tools declared by its environment."""
from core import *
import random

def rng_for(label,index):
    return random.Random('agentbench.20261227.'+label+'.'+str(index))

def count_good(calls,name):
    return sum(c['name']==name and c['ok'] for c in calls)

def did(calls,*names):
    return all(count_good(calls,n)>0 for n in names)

def in_order(calls,*names):
    it = iter(calls)
    return all(any(c['ok'] and c['name']==n for c in it) for n in names)

def verdict(**criteria):
    return dict(ok=all(criteria.values()), checks={k:bool(v) for k,v in criteria.items()})

def opt(l,i):
    return l[i%len(l)]

def fmt(x):
    return f'{x:g}'

def clock(t):
    return f'{t//60:02d}:{t%60:02d}'

def clean(s):
    return re.sub(r'\s+',' ',s.casefold().replace('ё','е')).strip()

def eq(a,b,eps=1.e-6):
    if type(a) in (float,int) and type(b) in (float,int):
        return abs(a-b)<eps
    if isinstance(a,dict) and isinstance(b,dict):
        return a.keys()==b.keys() and all(eq(a[k],b[k],eps) for k in a)
    if isinstance(a,(list,tuple)) and isinstance(b,(list,tuple)):
        return len(a)==len(b) and all(eq(u,v,eps) for u,v in zip(a,b))
    return a==b

def scalar(x):
    return int(x) if int(x)==x else float(x)

def choices(seq,rng):
    return rng.sample(seq,len(seq))

def details(score,**extra):
    score.update(extra)
    return score

BASE = 'Работай через инструменты. Учитывай их ответы. Не сообщай об успехе без подтверждения. В конце коротко ответь по-русски.'
