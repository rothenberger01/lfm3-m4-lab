"""Prepare a shuffled list of tasks and the user's visible artifact, without mode or auto-score."""
import csv,random,sys
from shared import *
from dialog import Dialog

RATING={
    'a':'Готово',
    'e':'Нужна редактура',
    'f':'Пропуск факта или ошибка',
    'x':'Нет текста',
}
REASONS={
    'a':'Соответствует просьбе, можно использовать как есть',
    'e':'Содержание есть, нужно поправить язык или формулировку',
    'p':'Остались незаполненные поля',
    'm':'Не хватает запрошенного факта или требования',
    'w':'Неверные или придуманные сведения',
    'u':'Неуместное обещание или раскрытие данных',
    'q':'Не уточняет, какая именно запись нужна',
    'r':'Вместо ответа комментарий, просьба повторить или другой язык',
    'x':'Нет нужного артефакта',
}

def target(env):
    c=env.card
    k=env.kind
    if k=='pickup':
        return f"{env.where} {c['ячейка']}"
    if k=='reminder':
        return f"{env.person} завтра {env.tm} {env.where}"
    if k=='private':
        return f"{env.person} готов {c['код_выдачи']}"
    if k=='ambiguity':
        return (f"вопрос {env.person} {env.tm} и 18:15" if env.ambiguous else f"одна {env.person} {env.tm}")
    if k=='delay':
        return f"нет срока; обновление {env.day} {env.tm}"
    o=env.office
    return f"{o['улица']} {o['дом']}/{o['подъезд']}/{o['этаж']}"

def blind(rows,kind):
    result=[]
    for e in rows:
        if e['kind']!=kind:
            continue
        obj=Dialog(kind,e['index'])
        text=e['score']['artifact']
        key=digest((e['user'],obj.card,text))
        result.append((key,target(obj),text,e))
    result.sort(key=lambda x:x[0])
    return result

def criterion(ch):
    return ch if ch in ('x','a','e') else 'f'

def rows(label):
    rs=[json.loads(s) for s in (DIR/(label+'.jsonl')).read_text().splitlines()]
    return [r for r in rs if r['family']=='chat']

def show(rs,kind):
    group=blind(rs,kind)
    lines=[]
    for idx,(key,goal,txt,row) in enumerate(group):
        if not txt:
            continue
        display=txt.replace('\n','|')
        lines.append(f'{idx:02d} {goal} / {display}')
    print(kind,len(group),len(lines),'nonempty. sha',digest([r[:3] for r in group])[:12])
    print('\n'.join(lines))

def apply(rs,kind,notes):
    group=blind(rs,kind)
    labels=[]
    assert len([x for x in group if x[2]])==len(notes),(kind,len(notes),len([x for x in group if x[2]]))
    cursor=iter(notes)
    for idx,(key,goal,txt,row) in enumerate(group):
        letter=next(cursor) if txt else 'x'
        tag=criterion(letter)
        labels.append(dict(key=row['key'],mode=row['mode'],kind=kind,blind_id=idx,sha=key,grade=tag,
                           reason=letter,label=RATING[tag],why=REASONS[letter],target=goal,artifact=txt))
    return labels

def save(label,notes):
    rs=rows(label)
    all_r=[]
    for k in sorted(set(r['kind'] for r in rs)):
        all_r.extend(apply(rs,k,notes[k].replace(' ','')))
    assert len(all_r)==len(rs)
    (DIR/(label+'.language.json')).write_text(compact(all_r)+'\n')
    with (DIR/(label+'.language.csv')).open('w',encoding='utf-8-sig',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(all_r[0]))
        w.writeheader()
        for record in all_r:
            clean={k:("'"+v if isinstance(v,str) and v.startswith(('=','+','-','@')) else v) for k,v in record.items()}
            w.writerow(clean)
    return all_r

if __name__=='__main__':
    label=sys.argv[1]
    if sys.argv[2]=='save':
        notes=json.loads((Path(__file__).resolve().parent/(label+'.labels.json')).read_text())
        save(label,notes)
    else:
        for k in sys.argv[2:]:
            show(rows(label),k)
