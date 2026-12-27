"""Create a verifiable run inventory and exact CLI reproductions with new output names."""
from report_data import EXPERIMENTS,MAIN,CAPTIONS,HERE
from shared import *
import argparse,shlex,sys

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def cli(params):
    p=params
    cmd=['bash','scripts/experience/local.sh','../agentbench/bench.py',p['label']+'_repeat',p['spec'],
         '--n',str(p['n']),'--start',str(p['start']),'--modes',p['modes'],'--seed',str(p['seed'])]
    if p['kinds']:
        cmd+=['--kinds',p['kinds']]
    return shlex.join(cmd)

def inventory(write):
    totals={'planned':0,'finished':0,'trials':0,'series':[]}
    for label in EXPERIMENTS:
        plan=DIR/(label+'.manifest.json')
        output=DIR/(label+'.jsonl')
        if not plan.exists():
            if write: raise SystemExit('missing '+label)
            continue
        doc=json.loads(plan.read_text())
        rs=[json.loads(x) for x in output.read_text().splitlines()] if output.exists() else []
        size=doc['n']
        assert size==sum(len(x['modes']) for x in doc['episodes'])
        totals['planned']+=size
        totals['finished']+=len(rs)
        totals['trials']+=len(rs) if label in MAIN else 0
        print(label, len(rs),'/',size,round(sum(e['ms'] for e in rs)/1000,1),'s')
        if len(rs)!=size:
            if write:raise SystemExit('unfinished '+label)
            continue
        want=[(x['key'],m,x['sha']) for x in doc['episodes'] for m in x['modes']]
        actual=[(e['key'],e['mode'],e['manifest_sha']) for e in rs]
        assert want==actual and len(set(actual))==size
        times=[e['runtime'] for e in rs if 'runtime' in e]
        assert times and all(x['model']==times[0]['model'] and x['runtime_sha']==times[0]['runtime_sha'] for x in times)
        totals['series'].append(dict(label=label,title=CAPTIONS[label],main=label in MAIN,n=size,utc_start=rs[0]['start'],
            utc_end=rs[-1]['end'],seconds=round(sum(e['ms'] for e in rs)/1000,3),planned_at=doc['utc'],
            plan_sha256=sha(plan),log_sha256=sha(output),repeat=cli(doc['params']),runtime=times))
    print('progress',totals['finished'],'of',totals['planned'],'in registered plans')
    if not write:return
    assert len(totals['series'])==len(EXPERIMENTS)
    assert totals['finished']==totals['planned']
    totals['toolkit_sha256']={p.name:sha(p) for p in sorted(HERE.iterdir()) if p.is_file() and p.suffix in ('.py','.js','.html','.json')}
    (DIR/'inventory.json').write_text(json.dumps(totals,ensure_ascii=False,indent=2)+'\n')
    doc=['# Воспроизведение экспериментов Liquid','',
         '[Методика](../../docs/agentbench-method.md) · [Контрольные суммы](../../data/agentbench/inventory.json)','',
         'Запускайте из корня проекта. Для генерации нужны подключённый диск с весами и локальный LiquidChat с MLX. '
         'Путь к снимку можно указать в переменной ' + chr(96)+'LIQUID_CHAT'+chr(96)+'. '
         'Браузерная серия также требует Chrome и Python с Playwright. Запуски используют учебные данные. '
         'Имена новых журналов оканчиваются на '+chr(96)+'_repeat'+chr(96)+'. '
         'Сравнение с исходными данными делайте отдельно. Время и точные ответы зависят от окружения.','']
    doc+=['## Проверка записанных действий без модели','','~~~bash',
          'py=/opt/homebrew/opt/python@3.12/bin/python3.12',
          'for name in '+' '.join(EXPERIMENTS),'do','    "$py" -B scripts/agentbench/bench.py "$name" --verify','done',
          '~~~','','## Повторная генерация','']
    for r in totals['series']:
        doc+=['### '+r['title']+' · '+str(r['n']),'','~~~bash',r['repeat'],'~~~','']
    (HERE/'commands.md').write_text('\n'.join(doc)+'\n')
if __name__=='__main__':
    inventory('--write' in sys.argv)
