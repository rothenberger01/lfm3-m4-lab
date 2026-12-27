"""Prospective stopping-rule test on new SQLite data. Neither policy consults the expected answer."""
from shared import *
from tables import Tables,table
from interventions import EditSQL

CITIES=['Казань','Уфа','Самара','Омск','Сочи','Тула','Пермь','Томск']
TAGS=['запись','отгрузка','заказ','просмотр','оплата','встреча','визит','повтор','доставка','монтаж','регистрация','выдача']
PEOPLE=['Волга','Енисей','Обь','Плёс','Ручей','Тайга','Горизонт','Эхо','Атлас','Меридиан','Сатурн','Роса','Плато','Полет']

class LiveSQL(EditSQL):
    def __init__(self,k,i):
        super().__init__(k,i)
        j=i//2 if k in self.twins else i
        r=rng_for('live-sql-2.'+k,i)
        self.early=False
        self.published=None
        if k=='lookup':
            n=3701+j*13
            rows=[[n+d,'K'+str(1000+11*i+(d+4)),r.randint(0,77)] for d in range(-4,5)]
            self.state={'stock':table(choices(rows,r),sku='INT',shelf='TEXT',qty='INT')}
            self.goal=next(t[1] for t in rows if t[0]==n)
            self.user=f'Загляни через SQL в складской справочник. Нужна полка позиции с артикулом {n}. В ответе оставь один код полки.'
        elif k=='count':
            low=j*170+77
            city=opt(CITIES,j)
            rows=[[id0,city if id0%3 else 'Тверь',low+r.randint(-100,140)] for id0 in range(1,12)]
            rows.append([99,city,low])
            if i%2:
                for row in rows:
                    if row[0] in (1,2,4,5,7):row[2]=low+1
            else:
                for row in rows:
                    if row[0] in (1,2,4,5,7):row[2]=low-1
            self.state={'deals':table(choices(rows,r),id='INT',region='TEXT',amount='INT')}
            self.goal=sum(c==city and amt>low for _,c,amt in rows)
            self.user=f'Какое количество сделок относится к региону «{city}» и имеет сумму больше {low}? Посчитай через SQL. Только число.'
        elif k=='distinct':
            tag=opt(TAGS,i)
            n=r.randint(3,10)
            rows=[[810+t,tag] for t in range(n) for z in range(1+r.randrange(3))]
            rows.extend([[810,tag],[44,'прочее'],[45,'прочее'],[815,'прочее']])
            self.state={'events':table(choices(rows,r),client_id='INT',category='TEXT')}
            self.goal=n
            self.user=f'По журналу SQL посчитай уникальных клиентов в категории «{tag}». Независимо от числа событий одного клиента учитывай раз. В ответе только число.'
        elif k=='winner':
            people=choices(PEOPLE,r)[:5]
            rows=[]
            for n0,client in enumerate(people):
                rows+=[[client,r.randint(51,116),'оплачен'],[client,r.randint(90,140),'оплачен'],[client,r.randint(480,870),'отменён']]
            rows+=[[people[1],310,'оплачен'],[people[3],3100,'отменён']]
            self.goal=people[1]
            self.state={'orders':table(choices(rows,r),client='TEXT',amount='INT',status='TEXT')}
            self.user='В таблице заказов найди через SQL лидера по сумме оплаченных заказов. Нужны только строки со статусом «оплачен». Ответь одним именем клиента.'
        elif k=='join':
            people=choices(PEOPLE,r)[:5]
            ids=choices([130+i,290+i,350+i,490+i,520+i],r)
            who=people[0]
            customers=[[a,b] for a,b in zip(ids,people)]
            amounts=[r.randint(250,940) for _ in range(2+i%4)]
            lines=[[ids[0],v,'открыт'] for v in amounts]
            lines.extend([[ids[0],111,'оплачен'],[ids[2],4000,'открыт'],[ids[3],580,'открыт']])
            self.goal=sum(amounts)
            self.state={'customers':table(choices(customers,r),id='INT',name='TEXT'),
                'invoices':table(choices(lines,r),customer_id='INT',amount='INT',status='TEXT')}
            self.user=f'Две таблицы SQLite содержат клиентов и счета. Суммируй счета со статусом «открыт» для клиента «{who}». Укажи одну итоговую сумму числом.'
        else:raise KeyError(k)

    def system_for(self,mode):
        assert mode in ('flow','cell')
        self.early=(mode=='cell')
        return self.procedure

    def manifest(self):
        return {**super().manifest(),'policy':'flow=full conversation; cell=first nonempty scalar or same fallback'}

    def call(self,n,a):
        # Actions after a final answer in the same batch cannot replace it.
        require(self.published is None,'Ответ уже передан.')
        value=super().call(n,a)
        if n=='query' and self.early and not value['truncated'] and len(value['columns'])==1 and len(value['rows'])==1:
            cell=value['rows'][0][0]
            if type(cell) in (str,float,int) and str(cell).strip() and len(str(cell))<=96:
                self.published=cell
        return value

    def grade(self,h,ans):
        out=super().grade(h,ans)
        out['published']=self.published
        return out
