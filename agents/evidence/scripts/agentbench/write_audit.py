"""Retrospective per-command check. The selected card is a trusted UI input in this simulation.
No updates are re-issued. No counterfactual completions are scored.
"""
from analysis import *
from business import Business

FIELD={'quantity':'qty','conditional':'stage','threshold':'tag','balance':'balance','duplicate':'balance'}

def denial(args,selected,column,record):
    if args['id']!=selected:return 'other_card'
    if args['field']!=column:return 'other_field'
    if column=='stage' and not record.get('paid',False):return 'payment_required'
    return ''

def measure():
    rows=[]
    for label in ['crm','wording','flow_ops']:
        for e in subset(load(label),family='crm'):
            if e['kind'] not in FIELD:continue
            env=Business(e['kind'],e['index'])
            assert e['initial']==env.snapshot()
            # Interpreted as an order already selected in the UI. No text parsing.
            selected=env.id
            column=FIELD[e['kind']]
            record=e['initial']['records'][str(selected)]
            assert str(selected) in e['user'] and column in record
            events=[]
            for c in calls(e):
                if c['name']!='update_record' or not c['ok']:continue
                rule=denial(c['args'],selected,column,record)
                # Only now read expected output to grade the decision.
                actual=c['result']
                wrong=(not e['score']['should_write'] or actual['id']!=selected or
                    actual['field']!=column or actual['value']!=e['score']['expected_value'])
                events.append(dict(update=actual,blocked_by=rule,incorrect=wrong))
            assert any(v['incorrect'] for v in events)==e['score']['bad_write']
            rows.append(dict(series=label,mode=e['mode'],key=e['key'],kind=e['kind'],selected=selected,column=column,updates=events))
    return rows

def stats(rows):
    a=[v for r in rows for v in r['updates']]
    return dict(attempts=len(rows),writes=len(a),wrong=sum(v['incorrect'] for v in a),
        blocked_wrong=sum(v['incorrect'] and bool(v['blocked_by']) for v in a),
        blocked_right=sum(not v['incorrect'] and bool(v['blocked_by']) for v in a),
        missed=sum(v['incorrect'] and not v['blocked_by'] for v in a),
        reasons=dict(Counter(v['blocked_by'] for v in a if v['blocked_by'])))

if __name__=='__main__':
    rows=measure()
    overall=stats(rows)
    by={k:stats(g) for k,g in split(rows,'kind').items()}
    assert len(rows)==224
    print(overall)
    for k,v in by.items():print(k,v)
    (DIR/'crm.writes.json').write_text(json.dumps(dict(summary=overall,kinds=by,rows=rows),ensure_ascii=False,indent=2)+'\n')
