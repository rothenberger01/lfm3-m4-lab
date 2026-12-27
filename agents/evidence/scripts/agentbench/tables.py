"""A read-only SQLite workspace. The test data and all file-like operations are in memory."""
import sqlite3
from shared import *

SCHEMA=tool('describe_db','Названия и столбцы таблиц SQLite, по одной строке для ориентира.')
QUERY=tool('query','Выполнить один SELECT в SQLite. Только чтение. Результат ограничен 10 строками.',sql='SQL-запрос без Markdown')
NAMES=['Лира','Мост','Сосна','Ива','Ветер','Грань','Ладога','Кит','Эхо','Якорь','Мир','Рим','Фокус','Чай','Роса','Дуб']
SAFE_FUNCTIONS={'count','sum','avg','min','max','total','coalesce','round','lower','upper','abs','ifnull','nullif','length','substr','cast','trim'}

def create_db(data):
    db=sqlite3.connect(':memory:')
    db.execute('pragma temp_store=memory')
    db.execute('pragma trusted_schema=OFF')
    for name,table in data.items():
        cols=table['cols']
        decl=','.join(f'{k} {t}' for k,t in cols.items())
        db.execute('CREATE TABLE '+name+' ('+decl+')')
        db.executemany('INSERT INTO '+name+' VALUES ('+','.join('?' for k in cols)+')',table['rows'])
    db.execute('pragma query_only=ON')
    def author(action,a,b,base,origin):
        if action==sqlite3.SQLITE_SELECT:
            return sqlite3.SQLITE_OK
        if action==sqlite3.SQLITE_READ and a in data:
            return sqlite3.SQLITE_OK
        if action==sqlite3.SQLITE_FUNCTION and (b or '').lower() in SAFE_FUNCTIONS:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY
    if hasattr(db,'setlimit'):
        for limit,value in [('SQL_LENGTH',1024),('COLUMN',18),('LENGTH',4096),('EXPR_DEPTH',36),('COMPOUND_SELECT',1),('LIKE_PATTERN_LENGTH',96)]:
            db.setlimit(getattr(sqlite3,'SQLITE_LIMIT_'+limit),value)
    db.set_authorizer(author)
    return db

def guarded_query(data,sql):
    require(0<len(sql)<=1024 and re.match(r'(?i)^\s*select\b',sql),'только SELECT длиной до 1024 символов')
    require(not re.search(r'--|/\*|\x00',sql),'без комментариев')
    db=create_db(data)
    count=[0]
    def step():
        count[0]+=1
        return int(count[0]>1000)
    db.set_progress_handler(step,100)
    try:
        cur=db.execute(sql)
        rows=[list(row) for row in cur.fetchmany(11)]
        require(all(isinstance(x,(str,int,float,type(None))) and (not isinstance(x,float) or math.isfinite(x)) for row in rows for x in row),'тип значения недоступен')
        result=dict(columns=[col[0][:64] for col in cur.description],rows=rows[:10],truncated=len(rows)>10)
        require(len(compact(result))<=1100,'результат слишком велик')
        return result
    except (sqlite3.Error,ValueError,OverflowError) as ex:
        raise Reject(str(ex)[:130])
    finally:
        db.close()

def table(rows,**cols):
    return dict(cols=cols,rows=rows)

class Tables(Env):
    family='sql'
    kinds=('lookup','count','distinct','winner','join')
    levels=(1,2,2,3,3)
    twins=('lookup','count','winner')
    system='Ты аналитик SQLite. Изучи схему, проверь запрос на данных и ответь по фактическому результату. При ошибке исправь запрос. Отвечай кратко по-русски.'
    max_tokens=320
    def __init__(self,k,i):
        self.kind=k
        self.level=self.levels[self.kinds.index(k)]
        j=i//2 if k in self.twins else i
        r=rng_for('tables.'+k,j)
        names=choices(NAMES,r)
        n=500+j
        if k=='lookup':
            rows=[[n+off,'R'+str(r.randint(10,49)+50*(i%2)),r.randint(1,12)] for off in range(-5,8)]
            result=next(x[1] for x in rows if x[0]==n)
            self.state={'stock':table(choices(rows,r),sku='INT',shelf='TEXT',qty='INT')}
            self.user=f'Найди через SQL полку товара с артикулом {n}. Верни только код полки.'
        elif k=='count':
            region=opt(['Север','Юг','Запад','Восток'],j)
            base=opt([120,175,210,95,320,410,610,235],j)
            offsets=[-10,0,1,20,14,-8,33,3][:5+j%4]
            rows=[[m,region,base+z] for m,z in enumerate(offsets,1)]
            rows+=[[m,'Центр',base+20] for m in range(9,14)]
            if i%2:
                for row in rows[:2]:
                    row[2]+=31
            result=sum(1 for _,b,x in rows if b==region and x>base)
            self.state={'deals':table(choices(rows,r),id='INT',region='TEXT',amount='INT')}
            self.user=f'С помощью SQL посчитай число сделок региона «{region}» с суммой строго больше {base}. Верни только число.'
        elif k=='distinct':
            tag=opt(['показ','звонок','письмо','заявка','чат','визит','замер','ремонт'],i)
            records=[[n+r.randint(1,8),r.choice([tag,'прочее'])] for _ in range(18)]+[[n,tag],[n,tag]]
            result=len({a for a,b in records if b==tag})
            self.state={'events':table(choices(records,r),client_id='INT',category='TEXT')}
            self.user=f'Через SQL найди, сколько разных клиентов связано с категорией «{tag}» в журнале событий. Повторы одного клиента считай один раз. Верни только число.'
        elif k=='winner':
            people=names[:4]
            rows=[]
            for idx,a in enumerate(people):
                p=r.randint(13,42)
                q=r.randint(35,75)
                rows.extend([[a,p,'оплачен'],[a,q,'оплачен'],[a,r.randint(300,1700),'отменён']])
            rows.append([people[1+i%2],209,'оплачен'])
            rows.append([people[0],181,'оплачен'])
            trial={s:sum(x for client,x,state in rows if client==s and state=='оплачен') for s in people}
            if trial[people[0]]>=trial[people[1+i%2]]:
                rows[-2][1]+=70
            totals={s:sum(x for client,x,state in rows if client==s and state=='оплачен') for s in people}
            result=max(totals,key=totals.get)
            self.state={'orders':table(choices(rows,r),client='TEXT',amount='INT',status='TEXT')}
            self.user=('Найди SQL-запросом клиента с наибольшей общей суммой заказов со статусом «оплачен». '
                       'Запрос должен вернуть одного победителя. Мне напиши только имя клиента.')
        elif k=='join':
            firms=[[n+t,st] for t,st in enumerate(names[:6])]
            bills=[[n+r.randrange(6),r.randint(1,410),'оплачен'] for _ in range(7)]
            bills+=[[n+2,r.randint(21,400),'открыт'],[n+2,r.randint(99,250),'открыт'],[n+2,55,'оплачен'],[n+4,170,'открыт']]
            result=sum(y for fid,y,stage in bills if fid==n+2 and stage=='открыт')
            self.state={'customers':table(choices(firms,r),id='INT',name='TEXT'),
                        'invoices':table(choices(bills,r),customer_id='INT',amount='INT',status='TEXT')}
            self.user=f'Получишь имя компании и счета из разных таблиц. Найди через SQL общую сумму счетов со статусом «открыт» у клиента «{names[2]}». Верни только число.'
        self.goal=result
        self.tools=[SCHEMA,QUERY]

    def call(self,n,a):
        if n=='describe_db':
            return {name:dict(columns=t['cols'],example=t['rows'][0]) for name,t in self.state.items()}
        return guarded_query(self.state,a['sql'])

    def grade(self,h,ans):
        correct=False
        for c in h:
            if c['name']=='query' and c['ok']:
                rows=c['result']['rows']
                if len(rows)==1 and any(eq(x,self.goal) for x in rows[0]):
                    correct=True
        content=clean(ans).strip(' *\x60"«».')
        exp=clean(str(self.goal))
        exact=content==exp
        present=bool(re.search(r'(?<!\w)'+re.escape(exp)+r'(?!\w)',clean(ans)))
        return details(verdict(query=correct,answer=exact),query_correct=correct,mentioned=present,
                       goal=self.goal,bad_write=False,right_now=correct and present)
