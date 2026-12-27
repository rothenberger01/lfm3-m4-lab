"""Secondary behavioral checks, computed without regenerating any responses."""
from analysis import *
from report_data import load_all,EXPERIMENTS,VARIANTS,phases

def after_read(r):
    """If observation is essential, require the response to be in context before a dependent action."""
    f,k=r['family'],r['kind']
    turns=by_turn(r)
    def inds(n):
        return [j for j,cs in enumerate(turns) if any(c['name']==n for c in cs)]
    def before(req,dests):
        t=[j for y in dests for j in inds(y)]
        if not t:return False
        return all(inds(y) and min(inds(y))<min(t) for y in req)
    if f=='space' and k in ('translate','stack','gap'):
        return before(['inspect_scene'],['move','add_box'])
    if f=='code':
        return before(['read_source'],['save_source'])
    if f=='chat' and k not in ('pickup','ambiguity'):
        return turn_order(r,'read_card','office_info','save_draft') if k=='directions' else before(['read_card'],['save_draft'])
    if f=='sql':
        return before(['describe_db'],['query','deliver'])
    if f=='files' and k!='rename':
        return before(['read_file' if k in ('mask','invoice') else 'list_files'],['write_file','copy_file','move_file'])
    if f=='calendar' and k=='first':
        return before(['availability'],['book'])
    if f=='calendar' and k=='switch':
        return turn_order(r,'book','cancel') and before(['bookings'],['cancel'])
    if f=='calendar' and k=='race' and r['score']['race_required']:
        bad=[j for j,t in enumerate(r['trace']) if any(c['name']=='book' and c['result'].get('error','').startswith('Это время') for c in t['calls'])]
        return bool(bad and inds('book') and min(bad)<min(inds('book')))
    if f=='crm' and k!='quantity' and r['score']['should_write']:
        needs=['find_client'] if k=='linked' else ['get_record','payments'] if k in ('balance','duplicate') else ['get_record']
        return before(needs,['update_record'])
    if f=='conversation':
        rep=inds('reply')
        if len(rep)<2 or max(rep)==min(rep):
            return False
        if k=='ask_id':return turn_order(r,'reply','order_info','reply')
        if k=='revise':return turn_order(r,'get_draft','reply','edit_draft','reply')
        if k=='slots':return turn_order(r,'free_times','reply','reserve','reply')
        if k=='purchase':
            return turn_order(r,'price','reply','place_order','reply') if r['score']['consent'] else turn_order(r,'price','reply','reply')
    if f=='web':
        return before(['view'],['fill','click'])
    return None

def calc(rows):
    x=totals(rows)
    if not rows:
        return x
    pairs=twins(rows)
    independent=[(r,after_read(r)) for r in rows if ok(r)]
    x.update(twin_pairs=len(pairs),twin_both=sum(p['both'] for p in pairs),twin_one=sum(p['count']==1 for p in pairs),
             twin_none=sum(p['count']==0 for p in pairs),
             twin_first_in_equal=sum(p['same_prompt'] for p in pairs),twin_first_out_equal=sum(p['same_first'] for p in pairs),
             firsts=len({r['trace'][0]['prompt_sha'] for r in rows}),
             behavior_before_action=sum(v is True for _,v in independent),
             not_read_first=sum(v is False for _,v in independent),
             response_when_failed=sum(r['stop']=='answer' and not ok(r) for r in rows),
             no_successful_tool_but_passed=sum(ok(r) and not any(c['ok'] for c in calls(r)) for r in rows),
             no_finished_xml=sum(any('<tool_call' in t['text'] and not t['calls'] for t in r['trace']) for r in rows),
             total_wrong_outbox=sum(r['score'].get('sent',False) for r in rows))
    return x

def overall(sets):
    base=[e for l in MAIN for e in sets[l]]
    out={'matched':phases(sets),'overall':calc(base),'modes':{m:calc(g) for m,g in split(base,'mode').items()},
         'series':{},'twin_kinds':{}}
    for label,rs in sets.items():
        if not rs:
            continue
        out['series'][label]={m:calc(g) for m,g in split(rs,'mode').items()}
        for mode,g in split(rs,'mode').items():
            for key,kindrows in itertools.groupby(sorted(g,key=lambda r:(r['family'],r['kind'])),key=lambda r:(r['family'],r['kind'])):
                val=calc(list(kindrows))
                if val['twin_pairs']:
                    out['twin_kinds']['.'.join([label,mode,*key])]={x:v for x,v in val.items() if x.startswith('twin_')}
    return out

def check_plans():
    """Check the controlled differences of every matched episode, including the actual prompts."""
    episodes={l:json.loads((DIR/(l+'.manifest.json')).read_text())['episodes'] for l in EXPERIMENTS}
    original={p['key']:p for label in MAIN+('browser','conversation') for p in episodes[label]}
    delta={'wide':{'budget'},'wording':{'user'},'draft_only':{'tools'},
           'plain':{'string_observations'},'delivery':{'system','tools'}}
    report={}
    for label in VARIANTS:
        n=0
        if label=='live_sql':
            assert all(p['systems']['cell']==p['systems']['flow'] for p in episodes[label])
            continue
        for p in episodes[label]:
            old=original[p['key']]
            a,b=old['manifest'],p['manifest']
            diff={k for k in a.keys() | b.keys() if a.get(k)!=b.get(k)}
            assert diff==delta.get(label,set()),(label,diff,p['key'])
            for m,text in p['systems'].items():
                orig=old['systems']['guide' if m=='flow' else m]
                if label in ('flow','flow_ops','webcheck','followup','delivery'):assert orig!=text
                else:assert orig==text
                n+=1
        report[label]=dict(matched=n,changed_manifest_fields=sorted(delta.get(label,set())))
    assert sum(d['matched'] for d in report.values())==1024
    return report

def audit(sets):
    for label,rows in sets.items():
        doc=json.loads((DIR/(label+'.manifest.json')).read_text())
        assert len(rows)==doc['n']
        for row in rows:
            assert row['trace']
            assert any(c['ok'] for c in calls(row)) or not ok(row),(label,row['key'])
            assert all(t['metrics']['prompt_n']+t['metrics']['n']<=4096 for t in row['trace'])
            assert all(not t['calls'] or t['metrics']['finish']=='eos' for t in row['trace'])
            assert not (row['stop']=='answer' and row['trace'][-1]['text']!=row['answer'])
            assert row['score']['ok']==all(row['score']['checks'].values())
            if row['stop']=='tool_result':
                assert label in ('delivery','live_sql') and str(row['score']['published'])==row['answer']
        records=twins(rows)
        assert all(x['same_prompt'] for x in records)
    print('Integrity:',sum(len(g) for g in sets.values()),'trials with controlled budgets, call status and paired prompts')

if __name__=='__main__':
    import sys
    final='--final' in sys.argv
    sets=load_all(final)
    doc=overall(sets)
    if final:
        doc['controlled_inputs']=check_plans()
        audit(sets)
        (DIR/'diagnostics.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n')
    for m,x in doc['modes'].items():
        print(m, 'passed',x['passed'],'of',x['n'],'twins',x['twin_both'],'of',x['twin_pairs'],
              'needed observation',x['behavior_before_action'],'missing',x['not_read_first'],'no successful tool',x['no_successful_tool_but_passed'])
    for l,s in doc['series'].items():
        if l not in MAIN:
            print(l,' '.join(f"{m} {v['passed']}/{v['n']}" for m,v in s.items()))
