"""Observational stopping rule. Uses no target labels to choose a result.
Applied retroactively to model traces. This is not an extra model attempt or timing benchmark.
"""
from analysis import *
from sql_audit import fresh,match
from tables import Tables

def pick(r):
    cost=0
    for t in r['trace']:
        cost+=t['metrics']['total_ms']
        for c in t['calls']:
            if c['name']!='query' or not c['ok']:
                continue
            x=c['result']
            if x['truncated'] or len(x['columns'])!=1 or len(x['rows'])!=1:
                continue
            cell=x['rows'][0][0]
            if type(cell) not in (int,float,str) or not str(cell).strip() or len(str(cell))>96:
                continue
            return cell,c['args']['sql'],t['turn'],cost
    return None,None,None,None

def sql_policy(rs):
    out=[]
    for r in rs:
        if r['family']!='sql':
            continue
        cell,query,turn,ms=pick(r)
        good=cell is not None and eq(cell,r['score']['goal'])
        portable=False
        if cell is not None:
            env=Tables(r['kind'],r['index'])
            portable=True
            for m in range(24):
                db,want=fresh(env,r['index'],m)
                if not match(db,query,want):
                    portable=False
                    break
        out.append(dict(mode=r['mode'],key=r['key'],kind=r['kind'],series=r['label'],
                        served=cell is not None,good=good,answer=cell,
                        robust=portable,used=turn,turns=len(r['trace']),
                        duration=round(ms/1000,4) if ms else 0,elapsed=r['ms']/1000,
                        original=ok(r),hybrid=good if cell is not None else ok(r)))
    return out

def metrics(xs):
    served=[r for r in xs if r['served']]
    return dict(n=len(xs),served=len(served),correct=sum(r['good'] for r in served),
                robust=sum(r['robust'] and r['good'] for r in served),
                errors=sum(not r['good'] for r in served),model=sum(r['original'] for r in xs),
                hybrid=sum(r['hybrid'] for r in xs),earlier=sum(r['used']<r['turns'] for r in served),
                saved_turns=sum(r['turns']-r['used'] for r in served))
if __name__=='__main__':
    import sys
    for label in sys.argv[1:]:
        xs=sql_policy(load(label))
        (DIR/(label+'.readout.json')).write_text(compact(xs)+'\n')
        print(label,metrics(xs))
        for mode,rs in split(xs,'mode').items():
            print(' ',mode,metrics(rs))
