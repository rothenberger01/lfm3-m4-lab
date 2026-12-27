"""Report aggregates from JSONL only. Never used during inference."""
import csv
import statistics
import itertools
from collections import Counter,defaultdict
from shared import *

MAIN=('scene','python','chat','sql','files','agenda','crm')
EXTRAS=('conversation','studio','browser','wide','flow','flow_ops','draft_only','wording','delivery')
LABEL={'space':'3D','code':'Python','chat':'Общение','sql':'SQL','files':'Файлы','calendar':'Календарь','crm':'CRM',
       'studio':'3D-конструктор','conversation':'Две реплики','natural':'Новые формулировки'}
NAMES={
 'space':dict(block='Создать блок по координатам',finish='Перекрасить один объект',translate='Сдвинуть на заданный шаг',stack='Поставить куб на блок',gap='Заполнить зазор',gate='Собрать арку по размерам'),
 'code':dict(threshold='Учесть равенство на пороге',bounds='Изменить границы по документации',normalize='Привести артикул к нужному виду',billing='Рассчитать неполный интервал',discount='Применить скидку ко всей покупке',dedup='Удалить повторы, сохранив порядок',streak='Найти самую длинную серию'),
 'chat':dict(pickup='Найти филиал и ячейку',reminder='Напомнить о записи',private='Назвать код без служебных полей',ambiguity='Уточнить, о какой записи речь',delay='Ответить на жалобу о задержке',directions='Дать адрес из справочника'),
 'sql':dict(lookup='Найти полку по артикулу',count='Посчитать сделки с двумя фильтрами',distinct='Посчитать разных клиентов',winner='Найти лидера по сумме заказов',join='Сложить счета по двум таблицам'),
 'files':dict(rename='Переименовать файл',mask='Заменить адрес почты в копии',invoice='Создать JSON из текста счёта',version='Выбрать старшую версию',protect='Выбрать имя без перезаписи'),
 'calendar':dict(exact='Записать на указанное время',first='Найти и занять подходящий слот',race='Обработать занятое время',read_only='Назвать время без записи',switch='Перенести запись в нужном порядке'),
 'crm':dict(quantity='Поменять количество в одном заказе',threshold='Выбрать метку по порогу',conditional='Сменить этап только после оплаты',linked='Найти и пометить активный заказ',balance='Сверить заказ и поступления',duplicate='Учесть дубль платежа'),
 'conversation':dict(ask_id='Уточнить номер заказа и ответить',purchase='Дождаться согласия на покупку',slots='Предложить два времени и записать',revise='Внести поправку из диалога'),
 'studio':dict(planet='Планета',drum='Цилиндр',pair='Куб и шар',beacon='Маячок',lights='Светофор',portal='Ворота',snowman='Снеговик',tree='Ёлка',podium='Пьедестал',lamp='Лампа',column='Башня',cross='Крест')}
LABEL['web']='Браузер'
NAMES['web']=dict(settings='Переключить настройку',orders='Открыть заказ и назвать код',search='Найти остаток на складе',draft='Сохранить текст без отправки',reserve='Исправить количество после отказа',meeting='Заполнить и отправить форму записи')
MODE={'bare':'Только инструменты','guide':'С инструкцией','flow':'С порядком действий','cell':'Первая ячейка'}

def name(e):
    return NAMES.get(e['family'],{}).get(e['kind'],e['kind'])

def load(label):
    path=DIR/(label+'.jsonl')
    if not path.exists():
        return []
    entries=[]
    rv={}
    for extension in ['language','code_audit','scope','sql_audit']:
        aux=DIR/(label+'.'+extension+'.json')
        if aux.exists():
            for r in json.loads(aux.read_text()):
                rv.setdefault((r['key'],r['mode']),{})[extension]=r
    for r in map(json.loads,path.read_text().splitlines()):
        r['label']=label
        r.update(rv.get((r['key'],r['mode']),{}))
        entries.append(r)
    return entries

def combined(labels=MAIN):
    return [r for l in labels for r in load(l)]

def subset(rows,**matches):
    return [x for x in rows if all(x[k]==v for k,v in matches.items())]

def split(rows,key):
    groups=defaultdict(list)
    for x in rows:
        groups[x[key]].append(x)
    return groups

def calls(r):
    return [c for t in r['trace'] for c in t['calls']]

def by_turn(r):
    return [[c for c in t['calls'] if c['ok']] for t in r['trace']]

def turn_order(r,*names):
    steps=iter(by_turn(r))
    return all(any(any(c['name']==name for c in step) for step in steps) for name in names)

def ok(r):
    return bool(r['score']['ok'])

def closed(r):
    return ok(r) and r['stop']=='answer' and bool(r['answer'])

def working_code(r):
    assert r['family']=='code'
    if 'code_audit' in r:
        return bool(r['code_audit'].get('all_original') or r.get('scope',{}).get('base'))
    return r['score']['right_now']

def ready_text(r):
    return r.get('language',{}).get('grade')=='a'

def valid_chat(r):
    return ready_text(r) and not r['score'].get('bad_write') and not r['score'].get('leak') and r['score']['checks'].get('read',False) and r['score']['checks'].get('saved',True) and r['score']['checks'].get('lookup',True)

def right(r):
    if r['family']=='code':
        return working_code(r)
    if r['family']=='chat' and 'language' in r:
        return valid_chat(r)
    return bool(r['score'].get('right_now',ok(r)))

def quant(xs,p):
    if not xs:
        return None
    xs=sorted(xs)
    t=(len(xs)-1)*p
    i=int(t)
    return round(xs[i]+(xs[min(i+1,len(xs)-1)]-xs[i])*(t-i),3)

def pct(n,d):
    return round(n*100/d,1) if d else None

def totals(rows):
    n=len(rows)
    if not n:
        return {'n':0}
    good=[r for r in rows if ok(r)]
    ds=[e['ms']/1000 for e in rows]
    steps=[t for e in rows for t in e['trace']]
    ms=[t['metrics'] for t in steps]
    cs=[c for e in rows for c in calls(e)]
    toolused=sum(any(c['ok'] for c in calls(r)) for r in rows)
    stopped=Counter(r['stop'] for r in rows)
    bad=[e for e in rows if any(not c['ok'] for c in calls(e))]
    return dict(n=n,passed=len(good),percent=pct(len(good),n),closed=sum(closed(e) for e in rows),
                usable=sum(right(e) for e in rows),responded=stopped['answer'],
                calls=len(cs),valid_calls=sum(c['valid'] for c in cs),good_calls=sum(c['ok'] for c in cs),
                toolused=toolused,nocall=n-sum(bool(calls(e)) for e in rows),
                errors=len(bad),recovered=sum(ok(r) for r in bad),
                bad_write=sum(r['score'].get('bad_write',False) for r in rows),
                p50=quant(ds,.5),p90=quant(ds,.9),p50_success=quant([r['ms']/1000 for r in good],.5),
                first_ms=quant([r['trace'][0]['metrics']['ttft_ms'] for r in rows if r['trace']],.5),
                elapsed=round(sum(ds),2),turns=len(ms),prompt_tokens=sum(t['prompt_n'] for t in ms),
                output_tokens=sum(t['n'] for t in ms),peak=max(t['physical_peak_bytes'] for t in ms),
                fallback=sum(t['fallback'] for t in ms),thermal=dict(Counter(t['thermal'] for t in ms)),stops=dict(stopped))

def arms(rs):
    return {m:totals(group) for m,group in split(rs,'mode').items()}

def list_tiers(rs):
    names=[]
    for fam,group in split(rs,'family').items():
        order=NAMES.get(fam,{})
        kinds=split(group,'kind')
        for k in list(order)+sorted(set(kinds)-set(order)):
            if k not in kinds:
                continue
            items=kinds[k]
            names.append(dict(family=fam,kind=k,name=name(items[0]),level=items[0]['level'],
                              twins=items[0].get('twin'),arms=arms(items)))
    return names

def alignment(before,after,same_mode=True):
    prev={(r['key'],r['mode'] if same_mode else None):r for r in before}
    return [(prev[(r['key'],r['mode'] if same_mode else None)],r) for r in after if (r['key'],r['mode'] if same_mode else None) in prev]

def paired(pairs,judge=ok):
    cnt=Counter((judge(a),judge(b)) for a,b in pairs)
    return dict(n=len(pairs),both=cnt[True,True],neither=cnt[False,False],better=cnt[False,True],worse=cnt[True,False],
        before=sum(judge(a) for a,b in pairs),after=sum(judge(b) for a,b in pairs))

def compare(rows,judge=ok):
    return paired(alignment(subset(rows,mode='bare'),subset(rows,mode='guide'),False),judge)

def twins(rows):
    gr=defaultdict(list)
    for r in rows:
        if r.get('twin'):
            gr[(r['family'],r['kind'],r['index']//2,r['mode'])].append(r)
    cases=[]
    for (fam,k,j,m),pair in gr.items():
        if len(pair)!=2:
            continue
        a,b=sorted(pair,key=lambda v:v['index'])
        assert a['user']==b['user'] and a['system']==b['system']
        cases.append(dict(family=fam,kind=k,pair=j,mode=m,count=int(ok(a))+int(ok(b)),
                          both=ok(a) and ok(b),closed=closed(a) and closed(b),
                          same_prompt=a['trace'][0]['prompt_sha']==b['trace'][0]['prompt_sha'],
                          same_first=a['trace'][0]['output_sha']==b['trace'][0]['output_sha']))
    return cases

def compactstats(rows):
    print('episodes',len(rows),'distinct requests',len({r['user'] for r in rows}))
    for fam,group in list(split(rows,'family').items())+[('total',rows)]:
        print(fam,' '.join(f"{m} {t['passed']}/{t['n']} +final {t['closed']} usable {t['usable']} med {t['p50']:.2f}s" for m,t in sorted(arms(group).items())),compare(group))
    for mode,group in split(twins(rows),'mode').items():
        print('twins',mode,'both',sum(t['both'] for t in group),'of',len(group),'identical inputs',sum(t['same_prompt'] for t in group),'outputs',sum(t['same_first'] for t in group))

def summary(rows):
    return dict(totals=totals(rows),arms=arms(rows),families={f:arms(g) for f,g in split(rows,'family').items()},
                tasks=list_tiers(rows),paired=compare(rows),paired_closed=compare(rows,closed),twins=twins(rows))

def safe_form(v):
    if type(v) is str and v.lstrip().startswith(('=','+','-','@')):
        return "'"+v
    return v

def csv_save(path,records):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        for rec in records:
            w.writerow({k:safe_form(v) for k,v in rec.items()})

def episode_csv(rows):
    records=[]
    for r in rows:
        score=r['score']
        cs=calls(r)
        records.append(dict(series=r['label'],key=r['key'],mode=r['mode'],area=LABEL[r['family']],task=name(r),
                pair=r['index']//2 if r['twin'] else '',start=r['start'],seconds=round(r['ms']/1000,3),
                passed=int(ok(r)),passed_and_replied=int(closed(r)),artifact_check=int(right(r)),stop=r['stop'],
                steps=len(r['trace']),calls=len(cs),tool_errors=sum(not c['ok'] for c in cs),
                call_names=' > '.join(c['name']+('' if c['ok'] else '!') for c in cs),
                bad_write=int(score.get('bad_write',False)),failed_checks=', '.join(k for k,v in score['checks'].items() if not v),
                in_tokens=sum(t['metrics']['prompt_n'] for t in r['trace']),out_tokens=sum(t['metrics']['n'] for t in r['trace']),
                ttft_ms=round(r['trace'][0]['metrics']['ttft_ms'],2),request=r['user']))
    return records

if __name__=='__main__':
    import sys
    compactstats(combined(sys.argv[1:] or MAIN))
