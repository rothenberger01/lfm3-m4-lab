"""Self-contained report bundle with a check against the original logs. No weights or operating files."""
from report_data import *
from glb import verify
from ledger import sha
import zipfile,re,hashlib,io,sys
from collections import Counter
from html.parser import HTMLParser

PDF=HOME/'output'/'pdf'/'liquid-agent-lab.pdf'
ARCHIVE=DOC/'liquid-agent-lab.zip'
README='''# Liquid TASOR Lab

Для просмотра распакуйте архив целиком. Откройте docs/agentbench.html в браузере. Интернет не требуется. Для печати используйте output/pdf/liquid-agent-lab.pdf.

Подробные выводы находятся в docs/agentbench.md. Методика и команды проверки описаны в docs/agentbench-method.md. Интерактивный отчёт открывается и как отдельный файл. Для загрузки CSV и GLB сохраните структуру папок.

В data/agentbench находятся исходные журналы эксперимента, планы и контрольные суммы. Наборы данных вымышлены. В журнале есть неверные ответы, неисполняемые команды и черновики кода модели. Это результаты для разбора. Не запускайте содержимое журналов как программы.

Для повторной генерации нужны отдельно установленные LiquidChat, MLX и веса LFM3-1.7B с DFlash2. Укажите свой путь в LIQUID_CHAT. Для сверки большинства действий по готовым записям модель не нужна. Вариант скрипта запуска в архиве использует домашнюю папку текущего пользователя.

В файле SHA256SUMS указана контрольная сумма каждого файла архива.
'''
class Links(HTMLParser):
    def __init__(self):
        super().__init__();self.links=[];self.targets=set()
    def handle_starttag(self,tag,attributes):
        attrs=dict(attributes)
        if 'href' in attrs:self.links.append(attrs['href'])
        if 'id' in attrs:self.targets.add(attrs['id'])
        if tag in ['img','script','iframe','link','object']:assert not attrs.get('src') and not attrs.get('href')
def input_paths():
    result=[DOC/f for f in ('agentbench.html','agentbench.md','agentbench-method.md')]
    result+=[PDF,HOME/'scripts'/'experience'/'local.sh',HERE/'commands.md']
    result+=list(sorted(p for p in HERE.iterdir() if p.suffix in ('.py','.html','.js','.json') and p.is_file()))
    result+=list(sorted(p for p in SCENES.iterdir() if p.suffix in ('.json','.glb') and p.is_file()))
    aux={'diagnostics','episodes','task_results','summary','behavior','transfer','inventory','controls','web_controls','stress_controls','prompt_audit'}
    result+=list(sorted(p for p in DIR.iterdir() if p.name.split('.')[0] in set(EXPERIMENTS)|aux and p.suffix in ('.json','.csv','.jsonl')))
    assert all(f.is_file() and not f.is_symlink() and f.stat().st_size for f in result)
    assert len(set(result))==len(result)
    return result

def check(paths,quick=False):
    files=set(paths)
    inventory=json.loads((DIR/'inventory.json').read_text())
    assert len(inventory['series'])==len(EXPERIMENTS)
    assert inventory['trials']==1280
    keys=set()
    tally={}
    for series in inventory['series']:
        l=series['label'];p=DIR/(l+'.manifest.json');q=DIR/(l+'.jsonl')
        assert sha(p)==series['plan_sha256'] and sha(q)==series['log_sha256']
        assert p in files and q in files
        for e in map(json.loads,q.read_text().splitlines()):
            k=(l,e['key'],e['mode'])
            assert k not in keys
            keys.add(k)
            tally[k]=(int(ok(e)),int(closed(e)))
    for file,checksum in inventory['toolkit_sha256'].items():
        assert sha(HERE/file)==checksum,file
    total=len(keys)
    assert total==inventory['finished']==inventory['planned']
    recoded=json.loads((DIR/'prompt_audit.json').read_text())
    assert total==recoded['episodes']
    assert len(recoded['series'])==len(EXPERIMENTS)
    for target_file,count in [('episodes.csv',total),('task_results.csv',80),('transfer.csv',15)]:
        path=DIR/target_file
        assert path in files
        with path.open(encoding='utf-8-sig') as f:books=list(csv.DictReader(f))
        assert len(books)==count
        if target_file=='episodes.csv':
            assert {(x['series'],x['key'],x['mode']):(int(x['passed']),int(x['passed_and_replied'])) for x in books}==tally
    markup=(DOC/'agentbench.html').read_text()
    parsed=Links()
    parsed.feed(markup)
    data=json.JSONDecoder().raw_decode(markup.split('const D=',1)[1])[0]
    assert set((r['l'],r['id'],r['mode']) for r in data['rows'])==keys
    assert len(data['rows'])==total
    assert data['stats']==json.loads((DIR/'summary.json').read_text())
    assert recoded['prompts']==data['stats']['all']['turns'] and recoded['tokens']==data['stats']['all']['prompt_tokens']
    assert all((DOC/'agentbench.md').read_text().count(x)==0 for x in ('{{','}}','ПРОВЕРИТЬ'))
    for l,info in data['stats']['compare'].items():
        assert info['n']==sum(r['l']==l and (l!='live_sql' or r['mode']=='cell') for r in data['rows'])
    index=json.loads((SCENES/'index.json').read_text())
    assert data['gallery']==index and len(index)==17
    count=0
    for item0 in index:
        for m in ['goal','bare','guide']:
            obj=item0[m]
            meta=item0.get(m+'File')
            if not obj:assert meta is None;continue
            f=SCENES/meta['file']
            assert f in files and sha(f)==meta['sha256']
            assert verify(f.read_bytes(),obj)==meta['triangles']
            count+=1
    assert count==len([f for f in files if f.suffix=='.glb'])
    linkcount=0
    for file0 in files:
        if file0.name=='agentbench.html':links=parsed.links
        elif file0.suffix=='.md':links=re.findall(r'\]\(([^)]+)\)',file0.read_text())
        else:continue
        for link in links:
            loc,_,fragment=link.partition('#')
            dest=(file0.parent/loc).resolve() if loc else file0
            assert dest in files or (dest.is_dir() and any(dest in f.parents for f in files)),(file0,link)
            if fragment.startswith('run-'):
                assert tuple(fragment[4:].split('-')) in keys,link
            elif fragment:
                assert fragment in parsed.targets,link
            linkcount+=1
    assert PDF.read_bytes().startswith(b'%PDF-')
    print('Checked',total,'episodes,',count,'GLB files,',linkcount,'linked resources')
    return total

def writezip(paths,destination=ARCHIVE):
    payload=[('README.md',README.encode())]
    for file in paths:
        b=file.read_bytes()
        if file.name=='local.sh':
            b=b.replace(str(Path.home()).encode(),b'$HOME')
        payload.append((file.relative_to(HOME).as_posix(),b))
    for name,b in payload:
        assert not name.startswith('/') and '..' not in name.split('/')
        assert str(Path.home()).encode() not in b,name
    checks=''.join(hashlib.sha256(b).hexdigest()+'  '+name+'\n' for name,b in payload)
    payload.append(('SHA256SUMS',checks.encode()))
    with zipfile.ZipFile(destination,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name,b in payload:
            info=zipfile.ZipInfo(name,(2026,12,27,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            info.external_attr=(0o100755 if name.endswith('.sh') else 0o100644)<<16
            z.writestr(info,b)
    with zipfile.ZipFile(destination,'r') as z:
        assert z.testzip() is None
        assert len(z.namelist())==len(set(z.namelist()))==len(payload)
        for s in z.read('SHA256SUMS').decode().splitlines():
            h,fp=s.split('  ',1)
            assert hashlib.sha256(z.read(fp)).hexdigest()==h
            assert not fp.startswith('/') and '..' not in fp.split('/')
        print('Verified',destination.name,len(payload),'members',destination.stat().st_size,'bytes')
if __name__=='__main__':
    sourcefiles=input_paths()
    check(sourcefiles)
    if '--zip' in sys.argv:writezip(sourcefiles)
