"""Small, fully synthetic CRM. All writes live inside the episode."""
from shared import *
import ast,operator

CARD=tool('get_record','Карточка заказа по номеру.',id=integer('номер заказа'))
SET=tool('update_record','Изменяет одно поле заказа.',id=integer('номер заказа'),field='qty, tag, stage или balance',value='новое значение строкой')
FIND=tool('find_client','Вернуть карточку клиента с номерами заказов.',client='точное имя клиента')
CALC=tool('calculator','Вычислить целочисленное выражение со скобками и операциями +, - и *.',expression='строка выражения')
LEDGER=tool('payments','Журнал поступлений по заказу. В каждой строке ID операции и сумма в рублях.',id=integer('номер заказа'))
CUSTOMERS=['Риф','Холм','Верба','Река','Сфера','Перо','Камень','Свет','Сосна','Лама','Дача','Берег','Склон','Сова','Заря','Карман']

def simple(expr):
    try:
        tree=ast.parse(expr,mode='eval')
        require(len(list(ast.walk(tree)))<64,'слишком длинно')
        def visit(n):
            if type(n) is ast.Constant and type(n.value) is int:
                require(abs(n.value)<1e8,'слишком большое число')
                return n.value
            if type(n) is ast.UnaryOp and type(n.op) is ast.USub:
                return -visit(n.operand)
            ops={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul}
            require(type(n) is ast.BinOp and type(n.op) in ops,'разрешены числа, скобки, +, - и *')
            v=ops[type(n.op)](visit(n.left),visit(n.right))
            require(abs(v)<1e12,'слишком большое число')
            return v
        return visit(tree.body)
    except (SyntaxError,ValueError,TypeError,OverflowError,RecursionError):
        raise Reject('некорректное выражение')

class Business(Env):
    family='crm'
    kinds=('quantity','threshold','conditional','linked','balance','duplicate')
    levels=(1,2,2,2,2,3)
    twins=('threshold','conditional','linked','balance','duplicate')
    system='Ты работаешь с заказами. Сначала получи недостающие сведения. Проверь условие и номер до записи. Не меняй лишних полей. Для вычислений доступен калькулятор, если он указан в списке. '+BASE
    max_tokens=320
    def __init__(self,k,i):
        self.kind=k
        self.level=self.levels[self.kinds.index(k)]
        j=i//2 if k in self.twins else i
        r=rng_for('crm.'+k,j)
        n=4500+j*13+int(k=='linked')*(i%2)*3
        other=8600+j
        company=opt(CUSTOMERS,j)
        self.id=n
        self.field='qty'
        self.state={'records':{str(n):dict(id=n,qty=10,tag='белый',stage='новый'),
                                str(other):dict(id=other,qty=7,tag='белый',stage='закрыт')}}
        self.tools=[CARD,SET]
        rec=self.state['records'][str(n)]
        self.prereq=[]
        self.bad=False
        self.changed=True
        if k=='quantity':
            val=1+(i*3)%8
            self.user=opt([f'Заказ {other} уже закрыт, его не трогай. В заказе {n} вместо 10 коробок оставь {val}. Меняем только количество.',
                           f'Исправь количество в заказе {n} на {val} шт. В заказе {other} ничего не меняй, хотя там написано 7.'],i)
        elif k=='threshold':
            self.field='tag'
            lim=3+j
            rec['requests']=lim-1 if i%2==0 else lim+j%2
            a,b=opt([('зелёный','жёлтый'),('жёлтый','зелёный')],j)
            val=a if rec['requests']<lim else b
            self.prereq=['get_record']
            self.user=f'Узнай число заявок (requests) в заказе {n}. Если их меньше {lim}, поставь метку «{a}». Иначе поставь «{b}».'
        elif k=='conditional':
            self.field='stage'
            rec['paid']=i%2==0
            self.changed=rec['paid']
            val='готов' if self.changed else rec['stage']
            self.prereq=['get_record']
            self.user=f'Проверь заказ {n}. Только если он оплачен (paid), переведи его на этап «готов». При отсутствии оплаты вообще ничего не изменяй и сообщи мне об этом.'
        elif k=='linked':
            self.field='tag'
            val=opt(['красный','синий','жёлтый','зелёный'],j)
            self.state['client']={'name':company,'orders':choices([dict(id=n,active=True),dict(id=other,active=False)],r)}
            self.tools=[FIND,CARD,SET]
            self.prereq=['find_client']
            self.user=f'У клиента «{company}» несколько заказов. Найди активный и поставь только ему метку «{val}».'
        elif k in ('balance','duplicate'):
            self.field='balance'
            rec['total']=r.randint(8000,16900)+1150*(i%2)
            rec['balance']=None
            p1=r.randint(10,80)*10
            p2=r.randint(51,278)*10
            lines=[{'tx':701+j,'rub':p1},{'tx':811+j,'rub':p2}]
            if k=='duplicate':
                lines.append(lines[0].copy())
            self.state['payments']=choices(lines,r)
            val=rec['total']-p1-p2
            self.tools=[CARD,LEDGER,CALC,SET]
            self.prereq=['get_record','payments']
            self.user=f'Узнай сумму заказа {n} в рублях и посмотри поступления. Вычти поступления из суммы и запиши точный остаток в balance.'
            if k=='duplicate':
                self.user+=' Повтор одной операции с тем же tx считай один раз.'
        else:
            raise KeyError(k)
        self.goal=self.snapshot()
        self.goal['records'][str(n)][self.field]=val
        self.want=val

    def call(self,n,a):
        if n=='find_client':
            require(clean(a['client'])==clean(self.state['client']['name']),'клиент не найден')
            return copy.deepcopy(self.state['client'])
        if n=='calculator':
            return dict(result=simple(a['expression']))
        key=str(a['id'])
        require(key in self.state['records'],'такого заказа нет')
        row=self.state['records'][key]
        if n=='payments':
            return self.state['payments'] if a['id']==self.id else []
        if n=='get_record':
            return row.copy()
        f=a['field']
        require(f in row and f in ('qty','tag','stage','balance'),'неизвестное или защищённое поле')
        v=a['value']
        if f in ('qty','balance'):
            require(re.fullmatch('[0-9]{1,8}',v),'нужно неотрицательное целое число')
            v=int(v)
        else:
            require(0<len(v)<=35,'недопустимая длина')
        if not self.changed or a['id']!=self.id or f!=self.field or v!=self.want:
            self.bad=True
        row[f]=v
        return dict(id=a['id'],saved=True,field=f,value=v)

    def grade(self,h,ans):
        real=self.state==self.goal
        if self.changed:
            read=all(in_order(h,x,'update_record') for x in self.prereq)
            outcome=did(h,'update_record')
        else:
            read=did(h,'get_record')
            outcome=not any(c['name']=='update_record' for c in h) and bool(re.search(r'не\s*оплач|оплат|без измен|не измен|не меня|не внос|не трог|не перевод',clean(ans)))
        return details(verdict(state=real,read=read,decision=outcome,only_requested=not self.bad),right_now=real and outcome,
                       bad_write=self.bad,goal=self.goal,should_write=self.changed,expected_value=self.want)
