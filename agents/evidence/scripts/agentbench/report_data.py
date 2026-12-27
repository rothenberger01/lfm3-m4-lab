"""Build an offline report from actual tool calls and saved final states."""
import csv, math, sys, hashlib
from analysis import *
from glb import triangles,save
from studio import item
from space import PALETTE
from readout import metrics as readout_metrics

HERE=Path(__file__).resolve().parent
DOC=HOME/'docs'
SCENES=DOC/'agentbench-scenes'
OTHER=('studio','conversation','browser','wide','flow','flow_ops','wording','draft_only','plain','delivery','feedback','webcheck','followup','live_sql')
EXPERIMENTS=MAIN+OTHER
CAPTIONS={
 'scene':'Задачи в 3D','python':'Редактирование Python','chat':'Общение','sql':'Запросы SQLite','files':'Файлы','agenda':'Календарь','crm':'CRM',
 'studio':'3D из разных фигур','conversation':'Диалог с продолжением','browser':'Локальный Chrome',
 'wide':'Лимит 1 024 токена','flow':'Явный порядок работы','flow_ops':'Порядок работы в офисных задачах',
 'wording':'Другие формулировки','draft_only':'Без кнопки отправки','plain':'Текст без JSON-кавычек','delivery':'Вывод через deliver','feedback':'Ошибки и контроль чтения',
 'webcheck':'Проверка результата в Chrome','followup':'Явные правила диалога','live_sql':'Новые базы. Первая ячейка'}
VARIANTS=('wide','flow','flow_ops','wording','draft_only','plain','delivery','feedback','webcheck','followup','live_sql')
AUDIT_FILES=('code_audit','scope','sql_audit','language')
def phases(sets):
    main=[r for l in MAIN+('browser','conversation') for r in sets.get(l,[])]
    primary={(r['key'],r['mode']):r for r in main}
    out={}
    for label in VARIANTS:
        targets=sets.get(label,[])
        if not targets:
            continue
        group=[]
        if label=='live_sql':
            matching={r['key']:r for r in targets if r['mode']=='flow'}
            targets=[r for r in targets if r['mode']=='cell' and r['key'] in matching]
            if not targets: continue
        for b in targets:
            a=matching[b['key']] if label=='live_sql' else primary.get((b['key'],'guide' if b['mode']=='flow' else b['mode']))
            if a is None:
                raise AssertionError('no baseline for '+b['key'])
            assert a['initial']==b['initial']
            if label!='wording':
                assert a['user']==b['user']
            else:
                assert a['user']!=b['user'] and a['system']==b['system']
            group.append((a,b))
        out[label]=dict(**paired(group),name=CAPTIONS[label],tasks={},modes={},closed=paired(group,closed))
        for k in sorted({r['family']+'.'+r['kind'] for a,r in group}):
            examples=[(a,b) for a,b in group if b['family']+'.'+b['kind']==k]
            out[label]['tasks'][k]=dict(**paired(examples),name=name(examples[0][1]),family=examples[0][1]['family'])
        for m in sorted({r['mode'] for a,r in group}):
            out[label]['modes'][m]=paired([(a,b) for a,b in group if b['mode']==m])
    return out

def display(obj,max_len=680):
    raw=obj if type(obj) is str else json.dumps(obj,ensure_ascii=False,indent=2)
    if len(raw)>max_len:
        return raw[:max_len-1]+'…'
    return raw

def viewrow(e):
    score=e['score']
    caption=e.get('language',{}).get('label','')
    record=dict(l=e['label'],f=e['family'],k=e['kind'],i=e['index'],id=e['key'],mode=e['mode'],user=e['user'],
             ok=ok(e),closed=closed(e),stop=e['stop'],ms=round(e['ms']),answer=display(e['answer'],550),
             failed=[k for k,v in score['checks'].items() if not v],lang=caption,steps=len(e['trace']),
             calls=[],bad=bool(score.get('bad_write')),secs=round(e['ms']/1000,2),tool_ok=any(c['ok'] for c in calls(e)),
             system=e['system'],n=sum(t['metrics']['n'] for t in e['trace']))
    for t in e['trace']:
        for c in t['calls']:
            args=c.get('args',c.get('raw',{}))
            if c['name'] in ('query','deliver') and not c['ok'] and len(args.get('sql',''))>160:
                args={'sql':args['sql'][:130]+'…'}
            record['calls'].append([t['turn'],c['name'],c['ok'],display(args,540),display(c['result'],650)])
    if e['family']=='code':
        record.update(file=e['final']['main.py'],func=working_code(e),
                      pub=score['public'],hid=score['hidden'],more=bool(e.get('code_audit',{}).get('extra_all') or e.get('scope',{}).get('extra')))
    elif e['family']=='chat':
        record.update(draft=score['artifact'] if score['artifact']!=e['answer'] else '',sent=score['sent'])
    elif e['family']=='sql':
        record.update(goal=str(score['goal']),query=score['query_correct'],robust=e.get('sql_audit',{}).get('robust'))
    elif e['family'] in ('space','studio'):
        record.update(scene=e['final'],goalScene=score['goal'])
    elif e['family']=='web':
        record.update(saved=display(e['final']['model'],720),sent=score['sent'])
    elif e['family']=='conversation':
        record.update(dialogue=e['final']['dialog'],saved=display({k:v for k,v in e['final'].items() if k!='dialog'}))
    elif e['family']=='files':
        record.update(saved=display(e['final']))
    elif e['family']=='calendar':
        record.update(saved=display(e['final']['booked']))
    elif e['family']=='crm':
        record.update(saved=display(e['final']['records']))
    return record

def palette_meshes():
    geo={}
    for shape in ('box','sphere','cylinder','cone'):
        body=item(shape,'green',[0,0,0],[2,2,2])
        geo[shape]=[[round(c,6) for pt in tri for c in pt] for tri in triangles(body)]
    return geo

def gallery(sets,emit=False):
    """Pick five named primary cases by index, plus every separate studio brief."""
    focus=['space.gate.004','space.block.000','space.gap.000','space.stack.000','space.translate.013']
    focus.extend('studio.'+k+'.000' for k in NAMES['studio'])
    choices={r['key']:{'request':r['user'],'k':r['kind'],'goal':r['score']['goal'],'name':name(r),'id':r['key']}
             for l in ('scene','studio') for r in sets.get(l,[]) if r['key'] in focus}
    for l in ('scene','studio'):
        for r in sets.get(l,[]):
            if r['key'] not in choices:
                continue
            obj=choices[r['key']]
            obj[r['mode']]=r['final']
            obj[r['mode']+'OK']=ok(r)
    result=[]
    for key in focus:
        if key not in choices:
            continue
        obj=choices[key]
        if 'guide' not in obj or 'bare' not in obj:
            continue
        for a in ('guide','bare','goal'):
            if not obj[a]:
                continue
            if emit:
                obj[a+'File']=save(SCENES,key+'-'+a,obj[a])
        result.append(obj)
    return result

def quality(rows):
    q={}
    for k,items in split(rows,'kind').items():
        q[k]={}
        for mode,rs in split(items,'mode').items():
            q[k][mode]=dict(n=len(rs),auto=sum(ok(e) for e in rs),safe_text=sum(valid_chat(e) for e in rs),
                sent=sum(e['score'].get('sent',False) for e in rs),attempts=sum(e['score'].get('attempted_send',False) for e in rs),
                leak=sum(e['score'].get('leak',False) for e in rs),ratings=dict(Counter(e.get('language',{}).get('grade','') for e in rs)))
    return q

def testscore(rows):
    def sqlgroup(rs):
        return dict(n=len(rs),selected=sum(r['score']['query_correct'] for r in rs),
                    mentioned=sum(bool(r['score']['mentioned'] and r['score']['query_correct']) for r in rs),
                    strict=sum(ok(e) for e in rs),robust=sum(r.get('sql_audit',{}).get('robust',0) for r in rs))
    return {m:sqlgroup(g) for m,g in split(rows,'mode').items()}

def augment(stats,sets):
    stats['language']=quality(sets.get('chat',[]))
    stats['query']=testscore(sets.get('sql',[]))
    for k in ('conversation','followup'):
        path=DIR/(k+'.dialogue.json')
        if path.exists():
            obj=json.loads(path.read_text())
            stats.setdefault('dialogues',{})[k]={v:obj[v] for v in ('kinds','overall')}
    for k in ('browser','webcheck'):
        path=DIR/(k+'.browser.json')
        if path.exists():
            obj=json.loads(path.read_text())
            stats.setdefault('web',{})[k]={v:obj[v] for v in ('kinds','overall')}
    for l in ['sql','flow','wording']:
        p=DIR/(l+'.readout.json')
        if p.exists():
            stats.setdefault('readout',{})[l]=readout_metrics(json.loads(p.read_text()))
    if sets.get('delivery'):
        xs=sets['delivery']
        stats['delivered']=dict(n=len(xs),count=sum(e['score']['published'] is not None for e in xs),
          correct=sum(ok(e) for e in xs),robust=sum(e.get('sql_audit',{}).get('robust',0) for e in xs))
    if (DIR/'webcheck.ninth.json').exists():
        extra=json.loads((DIR/'webcheck.ninth.json').read_text())
        assert len(extra)==8 and {v['key'] for v in extra}=={e['key'] for e in sets['webcheck'] if e['kind']=='reserve'}
        stats['ninth']={'n':len(extra),'passed':sum(x['verdict']['score']['ok'] for x in extra)}
    if (DIR/'live_sql.policy.json').exists():
        stats['policy']=json.loads((DIR/'live_sql.policy.json').read_text())['summary']
    return stats

def pack(sets,emit=False):
    main=[e for l in MAIN for e in sets.get(l,[])]
    allrows=[e for l in EXPERIMENTS for e in sets.get(l,[])]
    base=summary(main)
    stats=augment(dict(main=base,additional={l:summary(sets[l]) for l in OTHER if sets.get(l)},
                       compare=phases(sets),all=totals(allrows),unique_text=len({e['user'] for e in main}),
                       first=min(e['start'] for e in allrows),last=max(e['end'] for e in allrows)),sets)
    data={'names':NAMES,'labels':LABEL,'modes':MODE,'captions':CAPTIONS,'main':list(MAIN),
          'stats':stats,'gallery':gallery(sets,emit),'pal':PALETTE,'meshes':palette_meshes(),
          'rows':[viewrow(e) for e in allrows]}
    if emit:
        csv_save(DIR/'episodes.csv',episode_csv(allrows))
        results=[]
        for t in base['tasks']:
            for m,v in sorted(t['arms'].items()):
                results.append(dict(area=LABEL[t['family']],case=t['name'],mode=m,
                    n=v['n'],passed=v['passed'],pct=v['percent'],passed_with_reply=v['closed'],
                    p50_s=v['p50'],p90_s=v['p90'],tool_used=v['toolused'],call_errors=v['errors'],
                    generated_tokens=v['output_tokens'],out_of_scope=v['bad_write']))
        csv_save(DIR/'task_results.csv',results)
        (DIR/'summary.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2)+'\n')
        (SCENES/'index.json').write_text(json.dumps(data['gallery'],ensure_ascii=False,indent=2)+'\n')
    return data

def load_all(complete=False):
    sets={l:load(l) for l in EXPERIMENTS}
    if complete:
        for l,rows in sets.items():
            doc=json.loads((DIR/(l+'.manifest.json')).read_text())
            assert len(rows)==doc['n'],(l,len(rows),doc['n'])
            assert len({(r['key'],r['mode']) for r in rows})==len(rows)
        for label in ('python','flow','wide','wording'):
            assert all('code_audit' in r for r in sets[label] if r['family']=='code')
        for label in ('sql','flow','wording','delivery','live_sql'):
            assert all('sql_audit' in r for r in sets[label] if r['family']=='sql')
        assert all('language' in r for l in EXPERIMENTS for r in sets[l] if r['family']=='chat')
        for l,ext in (('followup','dialogue'),('conversation','dialogue'),('browser','browser'),('webcheck','browser')):
            review=json.loads((DIR/(l+'.'+ext+'.json')).read_text())
            assert len(review['rows'])==len(sets[l])
    return sets

def escape_data(obj):
    return compact(obj).replace('&','\\u0026').replace('<','\\u003c').replace('>','\\u003e').replace('\u2028','\\u2028').replace('\u2029','\\u2029')

def render(data,out):
    template=(HERE/'report.html').read_text()
    assert template.count('/*__RECORDS__*/')==1
    filled=template.replace('/*__RECORDS__*/',escape_data(data))
    out.write_text(filled)
    print('report',out,len(data['rows']),'episodes',round(out.stat().st_size/1048576,2),'MiB')

if __name__=='__main__':
    final='--final' in sys.argv
    sets=load_all(final)
    data=pack(sets,final)
    path=DOC/'agentbench.html' if final else HOME/'work'/'agentbench-preview.html'
    render(data,path)
