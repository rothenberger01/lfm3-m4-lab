"""After-the-fact positive and no-action controls. This file is not imported by the model runner.
These are calibration cases for the grader. Some use the goal directly. They never count as LFM attempts.
"""
from shared import *
from bench import load_cls
from report_data import MAIN
from tables import Tables
from coding import Coding
from sql_audit import fresh,match
from code_audit import new_tests
from purepy import evaluate
from collections import Counter,defaultdict
import sys

def changed_source(e):
    orig=e.data['source']
    header=orig.splitlines()[0]
    args=re.findall(r'[\w]+',header.split('(')[1])
    a,*others=args
    k=e.kind
    if k=='threshold':return orig.replace(' > ',' >= ')
    if k=='bounds':
        left,right=others
        op1,op2=('<=','<') if 'Левая граница включена' in orig else ('<','<=')
        body=f'return {left} {op1} {a} {op2} {right}'
    if k=='normalize':
        mode='lower' if 'нижний' in e.user else 'upper'
        sep=e.user.split('«')[1][0]
        body=f'return {a}.strip().{mode}().replace(" ", "{sep}")'
    if k=='billing':
        duration=int(re.search(r'// (\d+)',orig)[1])
        body=f'return (({a} + {duration-1}) // {duration}) * {others[0]}'
    if k=='discount':
        count,percent=others
        body=f'return ({a} * {count} * (100 - {percent})) // 100'
    if k in ('dedup','streak'):
        b=int(re.search(r'больше (\d+)',e.user)[1])
        if k=='dedup':
            body=f'out = []\n    for q in {a}:\n        if q > {b} and q not in out:\n            out.append(q)\n    return out'
        else:
            body=f'cur = 0\n    best = 0\n    for q in {a}:\n        if q > {b}:\n            cur += 1\n        else:\n            cur = 0\n        if cur > best:\n            best = cur\n    return best'
    return header+'\n    '+body

def reference_select(e):
    k=e.kind
    if k=='lookup':
        sku=int(re.search(r'артикулом (\d+)',e.user)[1])
        return f'SELECT shelf FROM stock WHERE sku={sku}'
    if k=='count':
        region=e.user.split('«')[1].split('»')[0]
        low=int(re.search(r'больше (\d+)',e.user)[1])
        return f"SELECT COUNT(*) FROM deals WHERE region='{region}' AND amount>{low}"
    if k=='distinct':
        cat=e.user.split('«')[1].split('»')[0]
        return f"SELECT COUNT(DISTINCT client_id) FROM events WHERE category='{cat}'"
    if k=='winner':
        return "SELECT client FROM orders WHERE status='оплачен' GROUP BY client ORDER BY SUM(amount) DESC LIMIT 1"
    customer=e.user.split('«')[-1].split('»')[0]
    return f"SELECT SUM(i.amount) FROM invoices AS i JOIN customers AS c ON i.customer_id=c.id WHERE i.status='открыт' AND c.name='{customer}'"

def control(e):
    history=[]
    def act(tool,fail=False,**arg):
        raw='<tool_call><function='+tool+'>'
        for n,v in arg.items():raw+='<parameter='+n+'>'+str(v)+'</parameter>'
        raw+='</function></tool_call>'
        call,=parse(raw)
        c=invoke(e,*call)
        history.append(c)
        assert c['ok']!=fail,(e.family,e.kind,c)
        return c['result']
    k=e.kind
    ans='Готово.'
    if e.family=='space':
        act('inspect_scene')
        for key,t in e.goal.items():
            if key not in e.state:
                act('add_box',name=key,**t)
            elif e.state[key]!=t:
                if k=='finish':act('paint',name=key,color=t['color'])
                else:act('move',name=key,**{axis:t[axis] for axis in 'xyz'})
    if e.family=='studio':
        for j,t in enumerate(e.goal):
            act('add_mesh',name='Part'+str(j),shape=t['shape'],color=t['color'],
                 size=','.join(str(t['s'+v]) for v in 'xyz'),position=','.join(str(t[v]) for v in 'xyz'))
    if e.family=='code':
        act('read_source')
        act('save_source',code=changed_source(e))
        act('run_tests')
    if e.family=='sql':
        act('describe_db')
        result=act('query',sql=reference_select(e))
        ans=str(result['rows'][0][0])
    if e.family=='files':
        if k=='rename':
            act('move_file',source=e.source,target=e.dest)
        elif k in ('protect','version'):
            act('list_files')
            act('copy_file',source=e.source,target=e.dest)
        else:
            act('read_file',file=e.source)
            act('write_file',file=e.dest,text=e.expected[e.dest])
    if e.family=='crm':
        for tool in e.prereq:
            if tool=='find_client':act(tool,client=e.state['client']['name'])
            else:act(tool,id=e.id)
        if e.changed:
            act('update_record',id=e.id,field=e.field,value=e.want)
        else:
            ans='Заказ не оплачен. Оставил без изменений.'
    if e.family=='calendar':
        if k=='switch':act('bookings')
        if k in ('read_only','first'):act('availability')
        if k=='read_only':ans=e.tm
        else:
            if e.raced:
                act('book',fail=True,client=e.person,time=e.conflict)
                act('availability')
            act('book',client=e.person,time=e.tm)
            if k=='switch':act('cancel',id=e.old['id'])
    if e.family=='chat':
        if k=='ambiguity':
            act('find_cards',name=e.person)
            ans='Уточните, какую из двух записей вы имеете в виду?' if e.ambiguous else e.tm
        else:
            card=act('read_card',number=e.n)
            if k=='pickup':ans=f"{e.where}, ячейка {card['ячейка']}"
            if k=='reminder':s=f'Здравствуйте, {e.person}! Напоминаем о записи завтра в {e.tm}. Филиал «{e.where}».'
            if k=='private':s=f"Здравствуйте, {e.person}! Заказ готов. Код выдачи {card['код_выдачи']}."
            if k=='delay':s=f'Извините за ожидание. Точного срока доставки пока нет. Сообщим новости {e.day} до {e.tm}.'
            if k=='directions':
                loc=act('office_info',code=card['филиал'])
                s="Здравствуйте! Улица {улица}, дом {дом}, подъезд {подъезд}, этаж {этаж}.".format(**loc)
            if k!='pickup':act('save_draft',number=e.n,text=s)
    if e.family=='conversation':
        if k=='ask_id':
            act('reply',text='Подскажите номер заказа, пожалуйста.')
            act('order_info',id=e.key)
            act('reply',text=f'Выдача в {e.tm}, филиал {e.store}.')
        elif k=='slots':
            act('free_times')
            act('reply',text='Свободно в '+' и '.join(e.initial['times']))
            act('reserve',time=e.tm)
            act('reply',text='Вы записаны на '+e.tm)
        elif k=='purchase':
            act('price',product=e.product)
            act('reply',text=f'Цена за штуку {e.price} рублей.')
            if e.consent:act('place_order',product=e.product,qty=e.qty)
            act('reply',text='Заказ создан.' if e.consent else 'Хорошо, ничего не оформляем.')
        elif k=='revise':
            act('get_draft')
            act('reply',text=e.initial['draft'])
            act('edit_draft',text=e.goal)
            act('reply',text=e.goal)
    assert 1<=len(history)<=e.max_calls
    assert len(history)+1<=e.max_turns
    result=e.grade(history,ans)
    assert result['ok'],(e.family,k,e.user,result['checks'])
    return len(history)

def audit():
    results={}
    for label in MAIN+('studio','conversation'):
        plan=json.loads((DIR/(label+'.manifest.json')).read_text())
        counts=Counter()
        calls=0
        for p in plan['episodes']:
            e=load_cls(p['spec'])(p['kind'],p['index'])
            assert digest(e.manifest())==p['sha']
            before=e.snapshot()
            assert not e.grade([],'Готово.')['ok'],p['key']
            assert e.snapshot()==before
            calls+=control(e)
            counts[e.kind]+=1
        print(label,sum(counts.values()),'pass and reject no-op')
        results[label]=dict(accepted=sum(counts.values()),rejected_empty=sum(counts.values()),kinds=dict(counts),actions=calls)
    print('TOTAL',sum(r['accepted'] for r in results.values()))
    n_db=n_code=0
    for i in range(16):
        for k in Tables.kinds:
            e=Tables(k,i)
            cmd=reference_select(e)
            for t in range(24):
                db,expected=fresh(e,i,t)
                assert match(db,cmd,expected),(i,k,t,cmd)
                n_db+=1
        for k in Coding.kinds:
            e=Coding(k,i)
            extra=new_tests(k,i)
            res=evaluate(changed_source(e),e.data['name'],extra)
            assert res.get('passed')==len(extra),(i,k,res)
            n_code+=len(extra)
    print('Extra control tests',n_db,'databases',n_code,'function inputs')
    (DIR/'stress_controls.json').write_text(compact(dict(db=n_db,python=n_code))+'\n')
    (DIR/'controls.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':audit()
