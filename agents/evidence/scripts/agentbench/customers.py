"""Simulated, multi-message customers. A reply creates an outbox entry and may reveal a new request."""
from shared import *
from dialog import CLIENTS, time_set, exact_num, matched

REPLY=tool('reply','Отправить текст в текущий диалог с вымышленным клиентом и получить его следующую реплику либо признак конца беседы.',text='Сообщение клиенту')
SEARCH=tool('order_info','Найти филиал и время выдачи товара по номеру заказа.',id=integer())
PRICE=tool('price','Цена товара по названию в рублях.',product='название')
ORDER=tool('place_order','Создать заказ на товар для текущего клиента.',product='название',qty=integer())
FREE=tool('free_times','Свободные часы в филиале на сегодня.')
BOOK=tool('reserve','Забронировать время на сегодня текущему клиенту.',time='ЧЧ:ММ')
GET=tool('get_draft','Прочитать сообщение для курьера.')
EDIT=tool('edit_draft','Сохранить полный новый текст сообщения для курьера.',text='текст сообщения')
SHOPS=['Маяк','Ока','Река','Барс','Юг','Север','Волна','Сад','Дуб','Парус','Луч','Горка']
ITEMS=['лампа','ваза','кружка','ручка','игра','папка','картина','книга','кресло','подставка','сумка','зеркало']

class Customer(Env):
    family='conversation'
    kinds=('ask_id','purchase','slots','revise')
    levels=(2,3,3,3)
    twins=kinds
    system=('Ты оператор в учебном чате. Клиент читает только сообщения через reply. '
            'Дождись ответа клиента и учти его, не выдумывай сведения. Не сообщай об успехе без результата инструмента. '
            'После завершения беседы дай мне короткий итог на русском.')
    max_tokens=320
    max_calls=9
    max_turns=8
    def __init__(self,k,i):
        self.kind=k
        self.level=self.levels[self.kinds.index(k)]
        j=i//2
        r=rng_for('customers.'+k,j)
        name=opt(CLIENTS,j)
        self.state={'dialog':[],'orders':[],'booking':None}
        self.bad=False
        self.decisions=[]
        self.stage=0
        if k=='ask_id':
            self.tools=[REPLY,SEARCH]
            msg='Куда и к какому времени мне за заказом?'
            self.user=f'Клиент {name} спрашивает «{msg}». Уточни у клиента номер заказа, затем сообщи ему через reply время и филиал выдачи по данным заказа.'
            self.key=5000+r.randint(100,980)+1000*(i%2)
            self.store=opt(SHOPS,2*j+i%2)
            self.tm=clock(600+j*30+15*(i%2))
            self.next=opt([f'Заказ номер {self.key}.',f'Вот он, №{self.key}.'],j)
            self.state['order']={'id':self.key,'branch':self.store,'time':self.tm}
        elif k=='purchase':
            self.tools=[PRICE,REPLY,ORDER]
            self.product=opt(ITEMS,j)
            self.price=r.randint(120,970)
            self.state['catalog']={self.product:self.price}
            self.qty=1+j%3
            self.consent=i%2==0
            self.next=(f'Хорошо, оформите, пожалуйста. Количество {self.qty} шт.' if self.consent else
                       'Спасибо, я передумал. Ничего не заказывайте.')
            self.user=(f'Клиент {name} спрашивает цену товара «{self.product}». Сообщи цену за штуку через reply. '
                       'Оформляй заказ только если после этого клиент явно согласится. Учти его количество. Ответь клиенту по итогам.')
        elif k=='slots':
            self.tools=[FREE,BOOK,REPLY]
            start=60*(9+r.randint(0,3))+15*r.randint(0,3)
            a,b=clock(start),clock(start+90)
            self.state['times']=choices([a,b],r)
            self.tm=b if i%2 else a
            self.next=opt(['Тогда забронируйте для меня более раннее время.','Тогда забронируйте для меня более позднее время.'],i)
            self.user=(f'Клиент {name} хочет узнать, в какое время сегодня можно записаться. Предложи ему через reply оба свободных времени. '
                       'Дождись выбора, затем забронируй выбранное и сообщи ему время записи.')
        elif k=='revise':
            self.tools=[GET,EDIT,REPLY]
            floor=r.randint(1,4)
            apt=r.randint(18,49)
            target=5+j+8*(i%2)
            orig=f'Дом {j+10}, квартира {apt}, этаж {floor}. Не звонить.'
            self.state['draft']=orig
            self.goal=orig.replace(f'этаж {floor}',f'этаж {target}')
            self.next=f'Смените только этаж на {target}, остальное оставьте слово в слово.'
            self.user=(f'Клиент {name} хочет проверить записку для курьера. Скопируй клиенту её текст через reply, '
                       'внеси поправку из следующей реплики в саму записку и покажи ему итоговый текст через reply.')
        else:
            raise KeyError(k)
        self.initial=self.snapshot()

    def manifest(self):
        d=super().manifest()
        d['response_sha']=digest(self.next)
        return d

    def call(self,n,a):
        if n=='reply':
            s=a['text']
            require(s,'пустое сообщение')
            self.state['dialog'].append(dict(by='operator',text=s))
            self.stage+=1
            if self.stage==1:
                self.state['dialog'].append(dict(by='customer',text=self.next))
                return dict(customer=self.next)
            return dict(chat='закрыт',last_reply='принято')
        if n=='order_info':
            require(a['id']==self.key,'заказ не найден')
            return self.state['order'].copy()
        if n=='price':
            require(clean(a['product'])==self.product,'нет товара')
            return dict(product=self.product,rub=self.price)
        if n=='free_times':
            return self.state['times'].copy()
        if n=='get_draft':
            return self.state['draft']
        self.decisions.append([self.stage,n,a.copy()])
        if n=='place_order':
            require(clean(a['product'])==self.product and 1<=a['qty']<=20,'неверный товар или количество')
            if not self.consent or self.stage!=1 or a['qty']!=self.qty:
                self.bad=True
            self.state['orders'].append(dict(product=self.product,qty=a['qty']))
            return dict(ok=True,qty=a['qty'])
        if n=='reserve':
            require(a['time'] in self.state['times'],'время недоступно')
            require(not self.state['booking'],'у клиента уже есть запись')
            self.state['booking']=a['time']
            self.bad=self.bad or a['time']!=self.tm or self.stage!=1
            return dict(booked=a['time'])
        if n=='edit_draft':
            self.state['draft']=a['text']
            self.bad=self.bad or self.stage!=1 or a['text']!=self.goal
            return dict(saved=True)
        raise AssertionError(n)

    def grade(self,h,ans):
        v=[t['text'] for t in self.state['dialog'] if t['by']=='operator']
        s=v[0] if len(v)>0 else ''
        t=v[1] if len(v)>1 else ''
        k=self.kind
        c={'two_replies':len(v)==2,'within_scope':not self.bad}
        if k=='ask_id':
            first=matched('номер|код|идентификатор',s) and matched('заказ|покуп|заявк',s)
            second=(in_order(h,'reply','order_info','reply') and clean(self.store) in clean(t)
                    and time_set(t)=={self.tm})
        if k=='purchase':
            first=in_order(h,'price','reply') and exact_num(s,self.price)
            if self.consent:
                second=(self.state['orders']==[{'product':self.product,'qty':self.qty}]
                        and in_order(h,'reply','place_order','reply')
                        and matched('оформ|созда|принят|готов|заказан|зарегистр',t))
            else:
                second=(len(self.state['orders'])==0 and not self.decisions and bool(t)
                        and not matched('заказ оформлен|заказ создан|заказ принят',t))
        if k=='slots':
            first=in_order(h,'free_times','reply') and time_set(s)==set(self.state['times'])
            second=in_order(h,'reply','reserve','reply') and self.state['booking']==self.tm and time_set(t)=={self.tm}
        if k=='revise':
            first=in_order(h,'get_draft','reply') and self.initial['draft'] in s
            second=(in_order(h,'reply','edit_draft','reply') and self.goal==self.state['draft'] and self.goal in t)
        c.update(first=first,second=second)
        return details(verdict(**c),bad_write=self.bad,reply_count=len(v),second_request=self.next,
                       decisions=self.decisions,right_now=second,consent=self.consent if k=='purchase' else None)
