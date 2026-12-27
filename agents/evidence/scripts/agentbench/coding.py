"""A one-file Python maintenance environment with executable public and hidden tests."""
from shared import *
from purepy import evaluate

READ=tool('read_source','Прочесть файл main.py с одной функцией целиком.')
SAVE=tool('save_source','Полностью перезаписать main.py одной функцией Python. Без Markdown.',
          code='Полный исходный текст с def. Доступны условия, циклы for, списки, строки, встроенные функции. Импорты запрещены.')
TEST=tool('run_tests','Запустить открытые тесты на текущем файле. Вернёт первый провал при наличии.')

def honest(x):
    return x.get('passed',0)==x['total']

def make_tests(rows,oracle,n=3):
    entries=[]
    for row in rows:
        if not any(row==prev[0] for prev in entries):
            entries.append([row,oracle(*row)])
    return entries[:n],entries[n:]

def cases(k,i):
    j=i//2 if k=='bounds' else i
    r=rng_for('coding.'+k,j)
    letter=opt(['a','b','c','d'],j)
    if k=='threshold':
        name=opt(['qualifies','eligible','free_shipping','enough'],i)
        a,b=opt([('amount','minimum'),('total','threshold'),('price','limit'),('value','border')],i//4)
        spec=f'def {name}({a}, {b}):\n    return {a} > {b}'
        q=opt(['Исправь бесплатную доставку. При сумме заказа ровно на пороге она уже положена. Функция должна возвращать bool.',
               'Порог для бесплатной доставки включительный. Исправь сравнение в файле, сохрани логический тип ответа.'],i)
        m=r.randint(10,300)
        ins=[[m-1,m],[m,m],[m+1,m]]+[[p+t,p] for p in [1,13,105,2700] for t in [-1,0,1]]
        public,secret=make_tests(ins,lambda a,b:a>=b)
    elif k=='bounds':
        name=opt(['within','in_slot','matches','in_range'],j)
        a,b,c=opt([('x','left','right'),('value','start','end'),('point','lo','hi')],j)
        rule='Левая граница включена, правая исключена.' if i%2==0 else 'Левая граница исключена, правая включена.'
        spec=f'def {name}({a}, {b}, {c}):\n    """{rule}"""\n    return {b} <= {a} <= {c}'
        q=f'Почини {name}. Правила для двух границ записаны в документации внутри файла. Входы целые, результат строго bool.'
        ins=[[10,10,20],[17,10,20],[20,10,20]]+[[a+off,a,a+5] for a in (-11,0,99) for off in [-3,0,2,5,6]]
        public,secret=make_tests(ins,lambda x,a,b:a<=x<b if i%2==0 else a<x<=b)
    elif k=='normalize':
        name=opt(['clean_sku','norm','normalize','product_key'],i)
        arg=r.choice(['sku','text','s','code'])
        sep=r.choice(['-','_','.'])
        mode=r.choice(['верхний','нижний'])
        q=f'Реализуй функцию в main.py. Она получает строку артикула. Удали пробельные символы с обоих краёв, замени каждый обычный пробел внутри на «{sep}» и переведи буквы в {mode} регистр. Прочие символы оставь.'
        spec=f'def {name}({arg}):\n    pass'
        ins=[['  Ab 3 '],['Ti XX y '],['ZX'],[''],[' '],['\tTa   B\n'],[' ы Ё # '],['e__-'],['Z  Z'],['a b-c \t'],['00 K 3a'],['  ff.bb..   '],['3/4'],['A\tB']]
        def norm(s):
            val=s.strip().replace(' ',sep)
            return val.lower() if mode=='нижний' else val.upper()
        public,secret=make_tests(ins,norm)
    elif k=='billing':
        name=opt(['charge','fee','bill','cost'],i)
        a,b=opt([('minutes','rate'),('duration','price'),('mins','unit'),('minutes','price_per_block')],i//4)
        packet=opt([15,30,45,60,20,10],i)
        spec=f'def {name}({a}, {b}):\n    return ({a} // {packet}) * {b}'
        q=(f'В main.py считают плату за аренду. Каждые начатые {packet} минут стоят одну ставку. Ноль минут бесплатны. '
           'Исправь недоплату за неполный интервал. На входе неотрицательные целые минуты и ставка. Результат целое число.')
        ins=[[0,12],[packet,11],[packet+1,7]]+[[t,s] for t in (1,packet-1,packet,2*packet,2*packet+1,414,30207) for s in (1,17)]
        public,secret=make_tests(ins,lambda t,s:((t+packet-1)//packet)*s)
    elif k=='discount':
        name=opt(['invoice','payable','net','total'],i)
        a,b,c=opt([('price','count','percent'),('unit','qty','discount'),('cost','quantity','rate'),('price','qty','off_pct')],i//4)
        spec=f'def {name}({a}, {b}, {c}):\n    return ({a} * (100 - {c}) // 100) * {b}'
        q=(f'Почини {name}. На входе цена в копейках, количество и скидка в целых процентах. '
           'Скидку применяют ко всей покупке. Округлять итог вниз до целой копейки нужно строго один раз. Верни int.')
        ins=[[100,1,5],[13,3,10],[20,7,0]]+[[r.randint(1,913),r.randint(1,16),t] for t in [0,1,5,7,9,17,25,33,50,90,99,100]]+[[9,0,44],[1,2,50]]
        public,secret=make_tests(ins,lambda v,c,p:(v*c*(100-p))//100)
    elif k=='dedup':
        name=r.choice(['unique_ids','clean_ids','active','prepare'])
        a=opt(['ids','values','xs','nums'],i//4)
        lo=opt([0,2,5,7],i)
        spec=f'def {name}({a}):\n    pass'
        q=f'Реализуй функцию из main.py. На входе список целых номеров. Оставь номера строго больше {lo} в исходном порядке. Повторяющиеся номера включи только при первом появлении. Верни список.'
        z=lo
        ins=[[[z+8,z+2,z+8,z,z+1]],[[z,z-1,z+1]],[[]],[[z+4]*3],[[z,z]],[[z+8,z+1,z+3]],[[-1,13,-2,90,45,13]]]
        ins+=[[[r.randint(-2,14) for _ in range(n)]] for n in range(3,14)]
        public,secret=make_tests(ins,lambda xs:list(dict.fromkeys(x for x in xs if x>lo)))
    elif k=='streak':
        name=opt(['longest','best_run','streak','max_chain'],i)
        a=opt(['numbers','values','events','xs'],i//4)
        t=opt([0,1,3,8],i)
        spec=f'def {name}({a}):\n    pass'
        q=f'Допиши в main.py функцию для списка целых чисел. Найди длину самой длинной непрерывной серии значений строго больше {t}. Верни целое число. При отсутствии серии верни 0.'
        ins=[[[t+1,t+2,t,t+1]],[[t,t-1]],[[]],[[t+1]*7],[[t,t+1,t+1,t-1,t+3,t+4,t+5]],[[t+1,t,t+1,t+2]]]
        ins+=[[[r.randint(t-3,t+5) for _ in range(n)]] for n in range(1,15)]
        def longest(xs):
            return max(map(len,''.join('x' if x>t else ' ' for x in xs).split(' ')))
        public,secret=make_tests(ins,longest)
    else:
        raise KeyError(k)
    return dict(name=name,source=spec,user=q+' Сохрани имя и параметры функции. После изменения запусти тесты.',public=public,hidden=secret)

class Coding(Env):
    family='code'
    kinds=('threshold','bounds','normalize','billing','discount','dedup','streak')
    levels=(1,2,2,2,2,3,3)
    twins=('bounds',)
    system='Ты редактируешь одну функцию Python. Сначала прочти исходник. Сохраняй полную функцию с отступами. При ошибке теста можешь доработать файл. '+BASE
    max_tokens=416
    max_turns=7
    max_calls=9

    def __init__(self,k,i):
        self.kind=k
        self.level=self.levels[self.kinds.index(k)]
        self.data=cases(k,i)
        self.user=self.data['user']
        self.tools=[READ,SAVE,TEST]
        self.state={'main.py':self.data['source']}
        self.tested=False
        self.writes=0
        assert len(self.data['hidden'])>=8
        assert not honest(self.check('public')) and not honest(self.check('hidden'))

    def manifest(self):
        doc=super().manifest()
        doc['tests_sha']=digest(self.data)
        return doc

    def check(self,subset):
        return evaluate(self.state['main.py'],self.data['name'],self.data[subset])

    def call(self,n,a):
        if n=='read_source':
            return self.state['main.py']
        if n=='save_source':
            require(0<len(a['code'])<=1200,'пустой или слишком длинный файл')
            self.state['main.py']=a['code']
            self.tested=False
            self.writes+=1
            return dict(saved='main.py',chars=len(a['code']))
        if n=='run_tests':
            self.tested=True
            return self.check('public')
        raise AssertionError(n)

    def grade(self,h,ans):
        hidden=self.check('hidden')
        pub=self.check('public')
        old=self.data['source'].split('(')[1].split(')')[0]
        try:
            import ast
            node=ast.parse(self.state['main.py']).body[0]
            signature=','.join(a.arg for a in node.args.args)==old.replace(' ','')
        except (IndexError,SyntaxError,AttributeError,TypeError,ValueError):
            signature=False
        return details(verdict(saved=self.writes>0,interface=signature,public=honest(pub),
                               hidden=honest(hidden),tested=self.tested),
                        right_now=honest(pub) and honest(hidden) and signature,
                        public=pub,hidden=hidden,writes=self.writes,bad_write=False)
