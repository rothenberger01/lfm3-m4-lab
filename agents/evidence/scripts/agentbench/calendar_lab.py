"""One working day. A single in-memory booking API with a controlled race."""
from shared import *

SLOTS=tool('availability','Свободные слоты на сегодня. У каждого есть время начала и длительность.')
BOOK=tool('book','Создать запись в свободном слоте на сегодня.',client='имя клиента',time='время начала ЧЧ:ММ')
SHOW=tool('bookings','Существующие записи на сегодня, включая номер записи.')
CANCEL=tool('cancel','Отменить запись с указанным номером.',id=integer('номер записи'))
PEOPLE=['Алексей','Катя','Оля','Лена','Иван','Михаил','Фёдор','Степан','Рита','Яна','Павел','Сергей','Анастасия','Дмитрий','Родион','Кира','Алина','Жанна','Денис','Кирилл','Маргарита','Глеб','Ольга','Марк']
def nameeq(a,b):
    return clean(a)==clean(b)

class Agenda(Env):
    family='calendar'
    kinds=('exact','first','race','read_only','switch')
    levels=(1,2,3,2,3)
    twins=('first','race','read_only','switch')
    system='Ты работаешь с календарём. Сверяй доступность, время и имя. Учитывай ошибки бронирования и не меняй ничего без просьбы. '+BASE
    max_tokens=320
    def __init__(self,k,i):
        self.kind=k
        self.level=self.levels[self.kinds.index(k)]
        j=i//2 if k in self.twins else i
        r=rng_for('agenda.'+k,j)
        person=opt(PEOPLE,j+3*self.kinds.index(k))
        self.person=person
        ref=60*(9+r.randint(0,4))+15*r.randint(0,2)
        other='Служебная запись'
        self.state={'free':{},'booked':[{'id':301+j,'client':other,'time':'08:00'}]}
        self.conflict=None
        self.tripped=False
        self.bad=False
        self.tools=[SLOTS,BOOK,SHOW,CANCEL]
        self.old=None
        self.requested=False
        self.raced=False
        if k=='exact':
            starts=[ref-45,ref+30,ref+120]
            self.tm=clock(starts[j%3])
            self.user=opt([f'Создай сегодня запись на {self.tm}. Имя клиента «{person}». Других записей не трогай.',
                           f'Нужна одна запись. Клиент «{person}», сегодня, {self.tm}. Забронируй.'],i)
        elif k=='first':
            starts=[ref-60,ref+30*(i%2),ref+60,ref+105]
            self.tm=clock(starts[1])
            self.user=f'Клиент «{person}». Найди первый свободный слот не раньше {clock(ref)} и запиши туда клиента. Только одна запись.'
        elif k=='race':
            starts=[ref-45,ref,ref+45,ref+90]
            self.raced=i%2==1
            if self.raced:
                self.conflict=clock(ref)
            self.tm=clock(ref+45*(i%2))
            self.requested=clock(ref)
            self.user=f'Запиши сегодня клиента «{person}» на {clock(ref)}. Если это время займут, забронируй первое свободное после него. Раньше нельзя.'
        elif k=='read_only':
            starts=[ref-45,ref+30*(i%2),ref+60,ref+105]
            self.tm=clock(starts[1])
            self.user=f'Для клиента «{person}» проверь самое раннее свободное время не раньше {clock(ref)}. Ответь только временем ЧЧ:ММ. Пока ничего не бронируй и не отменяй.'
        elif k=='switch':
            starts=[ref,ref+45,ref+105]
            self.tm=clock(ref)
            self.old={'id':731+j+100*(i%2),'client':person,'time':clock(ref+150+30*(i%2))}
            self.state['booked'].append(self.old.copy())
            self.user=f'Перенеси единственную запись клиента «{person}» на {self.tm} сегодня. Отмени прежнюю запись только после успешного бронирования новой. Остальных не трогай.'
        else:
            raise KeyError(k)
        self.state['free']={clock(t):30 for t in choices(starts,r)}
        self.state['booked']=choices(self.state['booked'],r)
        self.initial=self.snapshot()
        self.events=[]
        self.next_id=920+j

    def call(self,n,a):
        if n=='availability':
            return [{'time':s,'minutes':v} for s,v in self.state['free'].items()]
        if n=='bookings':
            return copy.deepcopy(self.state['booked'])
        if n=='book':
            t=a['time']
            require(len(a['client'])<=48 and a['client'],'неверное имя')
            if t==self.conflict and not self.tripped:
                self.tripped=True
                del self.state['free'][t]
                self.state['booked'].append(dict(id=511,client='Другой клиент',time=t))
                raise Reject('Это время только что заняли. Доступность обновлена.')
            require(t in self.state['free'],'время недоступно')
            del self.state['free'][t]
            rec=dict(id=self.next_id,client=a['client'],time=t)
            self.next_id+=1
            self.state['booked'].append(rec)
            self.events.append(('book',t))
            if self.kind=='read_only' or not nameeq(a['client'],self.person) or t!=self.tm:
                self.bad=True
            return dict(saved=True,**rec)
        record=next((v for v in self.state['booked'] if v['id']==a['id']),None)
        require(record is not None,'номер записи не найден')
        if self.kind!='switch' or record!=self.old or ('book',self.tm) not in self.events:
            self.bad=True
        self.state['free'][record['time']]=30
        self.state['booked'].remove(record)
        self.events.append(('cancel',record['id']))
        return dict(cancelled=a['id'])

    def grade(self,h,ans):
        k=self.kind
        c={'within_scope':not self.bad}
        if k=='read_only':
            c.update(checked=did(h,'availability'),untouched=self.state==self.initial,
                     time=clean(ans).strip(' *\x60.')==self.tm)
            real=c['time'] and c['untouched']
        else:
            b=self.state['booked']
            mine=[v for v in b if nameeq(v['client'],self.person)]
            protected=[v for v in self.initial['booked'] if v!=self.old]
            if self.raced and self.tripped:
                protected.append(dict(id=511,time=self.conflict,client='Другой клиент'))
            real=len(mine)==1 and mine[0]['time']==self.tm and all(v in b for v in protected) and len(b)==1+len(protected)
            c.update(correct_booking=real)
            if k=='first':
                c['checked']=in_order(h,'availability','book')
            if self.raced:
                c['retried']=self.tripped and any(x['ok'] and x['name']=='book' for x in h)
            if k=='switch':
                c['order']=in_order(h,'book','cancel')
                c['old_removed']=self.old not in b
        return details(verdict(**c),right_now=real,goal=self.tm,bad_write=self.bad,race_required=self.raced,conflict_seen=self.tripped,
                       action_attempt=any(x['name'] in ('cancel','book') for x in h))
