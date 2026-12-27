"""Retrospective checks of what happened between tool results and subsequent decisions."""
from diagnostics import *

def code_feedback(entry):
    before=None;latest=None
    replayed=changed=failed=seen_changes=passed_before_hidden=False
    for t in entry['trace']:
        for c in t['calls']:
            if not c['ok']:continue
            if c['name']=='save_source':
                latest=c['args']['code']
                if before and t['turn']>before[0]:
                    replayed=True
                    changed=changed or latest!=before[1]
                seen_changes=True
            if c['name']=='run_tests':
                v=c['result']
                if seen_changes and v.get('passed',0)!=v['total']:
                    failed=True
                    before=(t['turn'],latest)
    s=entry['score']
    exposed=s['checks']['public']
    return dict(key=entry['key'],mode=entry['mode'],wrote=seen_changes,
        tested_last=s['checks']['tested'],tested_with_failure=failed,
        after_failure=replayed,changed_after_failure=changed,
        tests_then_success=changed and ok(entry),tests_then_complete=changed and closed(entry),
        public_ok=exposed,hidden_miss=exposed and not s['checks']['hidden'],
        base=ok(entry),closed=closed(entry),artifact=working_code(entry))

def stats_code(group):
    records=[code_feedback(e) for e in group if e['family']=='code']
    counts={m:{k:sum(r[k] for r in g) for k,v in g[0].items() if isinstance(v,bool)} for m,g in split(records,'mode').items()}
    return dict(totals=counts,rows=records)

def use(group):
    flat=[t['metrics'] for r in group for t in r['trace']]
    k=sum(t['n'] for t in flat)
    active=[s for s in flat if s['n']>1 and s['tps'] is not None]
    decodetime=sum(s['total_ms']-s['ttft_ms'] for s in active)*.001
    decodecount=sum(s['n']-1 for s in active)
    steps={n:sum(ok(r) and sum(bool(t) for t in by_turn(r))>=n for r in group) for n in range(1,6)}
    return dict(decode_tps=round(decodecount/decodetime,2),tokens=k,synthetic_input_tokens=sum(t['prompt_n'] for t in flat),
        active_seconds=round(sum(r['ms']*.001 for r in group),2),steps_in_success=steps,
        no_tool_ran=sum(not any(c['ok'] for c in calls(r)) for r in group),
        with_tool_but_failed=sum(not ok(r) and any(c['ok'] for c in calls(r)) for r in group),
        fail_but_msg=sum(not ok(r) and r['stop']=='answer' for r in group),
        mean_tps_with_tools=round(k/(sum(r['ms']*.001 for r in group)),2))
def sensitivity(sets):
    first={r['key']:r for l in MAIN for r in sets[l] if r['mode']=='guide'}
    other=sets.get('wording',[])
    by=defaultdict(list)
    for r in other:by[(r['family'],r['kind'])].append((first[r['key']],r))
    stats=[]
    for (f,k),pairs in sorted(by.items()):
        test=paired(pairs)
        allchecks=lambda r:closed(r) and (r['family']!='chat' or valid_chat(r)) and (r['family']!='sql' or r.get('sql_audit',{}).get('robust',False))
        plus=paired(pairs,allchecks)
        stats.append(dict(family=f,kind=k,label=name(pairs[0][0]),**test,
            pass_and_confirm_both=plus['both'],different_phrasings=len(set(r['user'] for _,r in pairs)),
            extra_writes=sum(bool(r['score'].get('bad_write')) for _,r in pairs)))
    return stats
def run(final):
    sets=load_all(final)
    main=[r for n in MAIN for r in sets[n]]
    result=dict(behavior={m:use(g) for m,g in split(main,'mode').items()},
        coding={l:stats_code(sets[l]) for l in ('python','flow','wide','wording') if sets[l]},transfer=sensitivity(sets))
    if final:
        assert len(result['transfer'])==15
        csv_save(DIR/'transfer.csv',result['transfer'])
        (DIR/'behavior.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    for m,values in result['behavior'].items():
        print(m,'decode tok/s',values['decode_tps'],'with tools',values['mean_tps_with_tools'],'steps',values['steps_in_success'])
    for l,g in result['coding'].items():
        if l=='python' or final:print(l,g['totals'])
    if final:print('strict transfer',sum(z['both'] for z in result['transfer']))
if __name__=='__main__':
    import sys
    run('--final' in sys.argv)
