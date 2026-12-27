"""Prospective comparison on new SQL cases. Scoring and controls run outside inference."""
import sys
from analysis import *
from live_sql import LiveSQL
from sql_audit import fresh,match
from controls import reference_select
from readout import pick
from diagnostics import paired

def validate_plan():
    plan=json.loads((DIR/'live_sql.manifest.json').read_text())
    seen=set()
    seen_old={digest(r['initial']) for r in load('sql')}
    for p in plan['episodes']:
        assert p['systems']['flow']==p['systems']['cell']
        e=LiveSQL(p['kind'],p['index'])
        assert digest(e.manifest())==p['sha']
        assert digest(e.snapshot()) not in seen_old|seen
        seen.add(digest(e.snapshot()))
        c=reference_select(e)
        for m in ['cell','flow']:
            env=LiveSQL(p['kind'],p['index']);env.system_for(m)
            assert not env.grade([],'Готово')['ok']
            history=[invoke(env,'describe_db',{}),invoke(env,'query',{'sql':c})]
            assert all(x['ok'] for x in history)
            assert history[-1]['result']['rows']==[[e.goal]]
            assert env.grade(history,str(e.goal))['ok']
            if m=='cell':
                assert env.published==e.goal
            else:assert env.published is None
        for trial in range(24):
            data,expected=fresh(e,p['index'],trial)
            assert match(data,c,expected)
    assert len(seen)==60
    print('60 new initial states, 120 positive and negative controls, 1440 changed database checks')
    (DIR/'live_sql.controls.json').write_text(compact(dict(new_states=len(seen),accepted=120,rejected_empty=120,stress=1440))+'\n')

def sql_audit(rs):
    records=[]
    for r in rs:
        obj=LiveSQL(r['kind'],r['index'])
        is_terminal=r['stop']=='tool_result'
        if is_terminal:
            value,q,_,_=pick(r)
            assert value==r['score']['published']
            sql=q if ok(r) else None
        else:
            sql=next((c['args']['sql'] for c in calls(r) if c['ok'] and c['name']=='query' and match(obj.state,c['args']['sql'],obj.goal)),None)
            assert bool(sql)==r['score']['query_correct']
        passes=0
        if sql:
            for j in range(24):
                db,wanted=fresh(obj,r['index'],j)
                passes+=int(match(db,sql,wanted))
        records.append(dict(key=r['key'],mode=r['mode'],primary=ok(r),query=bool(sql),query_sha=digest(sql) if sql else None,
                          passed=passes,total=24 if sql else 0,robust=passes==24))
    (DIR/'live_sql.sql_audit.json').write_text(compact(records)+'\n')

def run():
    rs=load('live_sql')
    assert len(rs)==120
    sql_audit(rs)
    rs=load('live_sql')
    g0=subset(rs,mode='flow')
    g1=subset(rs,mode='cell')
    pairs=alignment(g0,g1,False)
    assert len(pairs)==60
    samples=[]
    for a,b in pairs:
        assert a['user']==b['user'] and a['initial']==b['initial'] and a['system']==b['system']
        equal_inputs=[x['prompt_sha'] for x in a['trace']][:len(b['trace'])]==[x['prompt_sha'] for x in b['trace']]
        equal_out=[x['output_sha'] for x in a['trace']][:len(b['trace'])]==[x['output_sha'] for x in b['trace']]
        assert a['trace'][0]['prompt_sha']==b['trace'][0]['prompt_sha']
        predicted,_,_,_=pick(a)
        got=b['score']['published']
        samples.append(dict(key=a['key'],kind=b['kind'],baseline=ok(a),automatic=ok(b),
            same_inputs=equal_inputs,same_tokens=equal_out,cell=got,first_agrees=predicted==got,
            first=predicted,expected=b['score']['goal'],published=got is not None,
            robust=ok(b) and b['sql_audit']['robust'],baseline_ms=a['ms'],automatic_ms=b['ms']))
    overall=paired(pairs)
    overall.update(before_queried=sum(e['score']['query_correct'] for e in g0),
        before_mentioned=sum(e['score']['query_correct'] and e['score']['mentioned'] for e in g0),
        before_changed=sum(e['sql_audit']['robust'] for e in g0),
        same_inputs=sum(r['same_inputs'] for r in samples),
        same_tokens=sum(r['same_tokens'] for r in samples),agrees=sum(r['first_agrees'] for r in samples),
        published=sum(r['published'] for r in samples),robust=sum(r['robust'] for r in samples),
        wrong_value=sum(r['published'] and not r['automatic'] for r in samples),
        fallback_success=sum(not r['published'] and r['automatic'] for r in samples),
        before_p50=totals(g0)['p50'],after_p50=totals(g1)['p50'],
        before_sum=totals(g0)['elapsed'],after_sum=totals(g1)['elapsed'])
    print('Prospective',overall)
    for k,g in split(samples,'kind').items():
        print(k,'baseline, cell, robust, wrong answer',sum(x['baseline'] for x in g),sum(x['automatic'] for x in g),sum(x['robust'] for x in g),sum(not x['automatic'] and x['published'] for x in g))
    (DIR/'live_sql.policy.json').write_text(json.dumps(dict(summary=overall,samples=samples),ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':
    validate_plan()
    if '--plan' not in sys.argv:run()
