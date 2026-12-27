"""Create immutable, paired manifests before sampling. Run locally or replay from the log."""
import argparse
import importlib
import os
import platform
import random
import statistics
import sys
from collections import Counter
from shared import *

HERE=Path(__file__).resolve().parent
def file_sha(p):
    with open(p,'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()

def load_cls(s):
    mod,cls=s.split(':')
    require(re.fullmatch(r'[a-z_0-9]+',mod) and re.fullmatch(r'[A-Z]\w+',cls),'invalid environment')
    return getattr(importlib.import_module(mod),cls)

def prep(spec,indices,kinds,modes,seed):
    all_env=[]
    for spec_item in spec.split(','):
        cls=load_cls(spec_item)
        select=kinds or cls.kinds
        all_env.extend((spec_item,k,i) for i in indices for k in select if k in cls.kinds)
    assert len(all_env)>0
    rng=random.Random(seed)
    rng.shuffle(all_env)
    plans=[]
    for ix,(spec_item,k,i) in enumerate(all_env):
        cls=load_cls(spec_item)
        inst=cls(k,i)
        man=inst.manifest()
        ms=modes.copy()
        rng.shuffle(ms)
        plans.append(dict(spec=spec_item,kind=k,index=i,key=f'{inst.family}.{k}.{i:03d}',modes=ms,
                          twin=bool(k in cls.twins),manifest=man,sha=digest(man),
                          systems={m:inst.system_for(m) for m in modes}))
    assert len({p['key'] for p in plans})==len(plans)
    return plans

def paths(label):
    assert re.fullmatch(r'[a-z0-9_-]+',label)
    return DIR/(label+'.manifest.json'),DIR/(label+'.jsonl')

def record(args):
    DIR.mkdir(exist_ok=True,parents=True)
    p,out=paths(args.label)
    modes=args.modes.split(',')
    assert len(set(modes))==len(modes)
    ks=args.kinds.split(',') if args.kinds else None
    plans=prep(args.spec,range(args.start,args.start+args.n),ks,modes,args.seed)
    hashes={fn.name:file_sha(fn) for fn in sorted(HERE.glob('*.py'))}
    doc=dict(utc=now(),label=args.label,params=vars(args),py_sha256=hashes,
             n=len(plans)*len(modes),episodes=plans)
    if not p.exists():
        with p.open('x') as f:
            print(compact(doc),file=f)
    else:
        old=json.loads(p.read_text())
        assert old['episodes']==plans and old['n']==doc['n'],'changed inputs'
    print('plan',p.name,file_sha(p),doc['n'],'episodes')
    return plans,out

def sample(args):
    plans,out=record(args)
    if args.plan:
        return
    done=set()
    if out.exists():
        if not args.resume:
            raise FileExistsError(out)
        done={(e['key'],e['mode']) for e in map(json.loads,out.read_text().splitlines())}
    import inference
    t0=time.perf_counter()
    r=inference.initialize()
    warmup=time.perf_counter()-t0
    print('warmup',round(warmup,3))
    runtime=dict(at=now(),py=platform.python_version(),arch=platform.machine(),
                 model=Path(os.environ.get('TARGET','')).name,draft=Path(os.environ.get('DFLASH','')).name,
                 context=inference.CONTEXT,load_warmup=warmup,
                 runtime_sha=file_sha(inference.__file__),profile_sha=file_sha(inference.ROOT/'tests/quick_profile.json'))
    total=sum(len(p['modes']) for p in plans)
    ask=time.perf_counter()
    count,seconds=0,0
    with out.open('a' if args.resume else 'x') as f:
        for p in plans:
            for m in p['modes']:
                if (p['key'],m) in done:
                    continue
                obj=load_cls(p['spec'])(p['kind'],p['index'])
                assert digest(obj.manifest())==p['sha']
                assert obj.system_for(m)==p['systems'][m]
                e=episode(r,obj,m,p['key'])
                assert e['manifest_sha']==p['sha']
                e.update(index=p['index'],twin=p['twin'])
                if count==0:
                    e['runtime']=runtime
                print(compact(e),file=f,flush=True)
                count+=1
                seconds+=e['ms']/1000
                n=len(done)+count
                if count%12==0 or count<=2 or n==total:
                    print(now(),n,'/',total,'mean_s',round(seconds/count,3),'remaining_s',round(seconds/count*(total-n)), compact(summarize(e)),flush=True)
    print('end',now(),count,'wall',round(time.perf_counter()-ask,3),'sha',file_sha(out))

def verify(label,partial=False):
    p,out=paths(label)
    doc=json.loads(p.read_text())
    entries={(p['key'],m):p for p in doc['episodes'] for m in p['modes']}
    seen=set()
    for e in map(json.loads,out.read_text().splitlines()):
        key=(e['key'],e['mode'])
        assert key in entries and key not in seen,key
        seen.add(key)
        plan=entries[key]
        env=load_cls(plan['spec'])(plan['kind'],plan['index'])
        assert digest(env.manifest())==plan['sha']==e['manifest_sha'],key
        assert env.user==e['user'] and env.system_for(e['mode'])==e['system']
        history=[]
        for t in e['trace']:
            if t['calls']:
                assert t['metrics']['finish']=='eos'
                raw=parse(t['text'])
                assert len(raw)==len(t['calls'])
                for (name,args),c in zip(raw,t['calls']):
                    resp=invoke(env,name,args)
                    assert resp==c,(key,resp,c)
                    history.append(resp)
        assert env.snapshot()==e['final'],key
        assert env.grade(history,e['answer'])==e['score'],key
    if not partial:
        assert len(seen)==len(entries)==doc['n']
    print(label,len(seen),'/',doc['n'],'replayed exactly',file_sha(out)[:16])

if __name__=='__main__':
    q=argparse.ArgumentParser()
    q.add_argument('label')
    q.add_argument('spec',nargs='?',default='space:Space')
    q.add_argument('--kinds')
    q.add_argument('--start',type=int,default=0)
    q.add_argument('--n',type=int,default=16)
    q.add_argument('--modes',default='bare,guide')
    q.add_argument('--seed',type=int,default=271226)
    q.add_argument('--plan',action='store_true')
    q.add_argument('--resume',action='store_true')
    q.add_argument('--verify',action='store_true')
    q.add_argument('--partial',action='store_true')
    args=q.parse_args()
    if args.verify:
        verify(args.label,args.partial)
    else:
        sample(args)
