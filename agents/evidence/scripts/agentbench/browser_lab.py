"""The model has three page tools. Only the harness can open/reset the fixed offline app."""
from shared import *
import atexit,subprocess,os,sys

INSPECT=tool('view','Показать видимую страницу. elements — строки [числовой id, тип элемента, подпись, значение поля].')
CLICK=tool('click','Нажать кнопку через её числовой id. Возвращает обновлённую страницу.',id=integer('id кнопки'))
FILL=tool('fill','Заполнить поле по числовому id, заменив весь текст поля. Возвращает обновлённую страницу.',id=integer('id поля'),text='значение')

class Driver:
    def __init__(self):
        env={k:os.environ[k] for k in ['HOME','PATH','TMPDIR','LANG','USER','LOGNAME','LC_ALL'] if k in os.environ}
        args=['/usr/bin/python3','-B',str(Path(__file__).with_name('web_driver.py'))]
        self.p=subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=None,
                                cwd=str(HOME),text=True,encoding='utf-8',env=env)
        self.version=json.loads(self.p.stdout.readline())['browser']
        atexit.register(self.close)
        print('isolated headless Chrome',self.version,flush=True)
    def call(self,msg):
        self.p.stdin.write(compact(msg)+'\n')
        self.p.stdin.flush()
        out=json.loads(self.p.stdout.readline())
        assert not out['blocked_requests'],'unexpected external request'
        return out
    def close(self):
        if self.p.poll() is None:
            self.p.stdin.write('{"op":"quit"}\n')
            self.p.stdin.flush()
            self.p.wait(timeout=12)

_DRIVER=None
def driver():
    global _DRIVER
    if _DRIVER is None:
        _DRIVER=Driver()
    return _DRIVER

CLIENTS=['Вера','Денис','Ирина','Борис','Максим','Ася','Лев','Олеся','Нина','София','Павел','Глеб']
class Browser(Env):
    family='web'
    kinds=('settings','orders','search','draft','reserve','meeting')
    levels=(2,2,2,2,3,3)
    twins=('orders','search','reserve')
    max_turns=8
    max_calls=10
    max_tokens=320
    system=('Ты работаешь в браузере. Сначала вызови view. Используй видимые id из elements. '
            'После каждого действия читай изменившуюся страницу, при ошибке исправь ввод. '
            'Не делай лишних действий. Подтверждай только то, что сделано. В конце коротко ответь по-русски.')

    def __init__(self,k,i):
        self.kind=k
        self.level=self.levels[self.kinds.index(k)]
        j=i//2 if k in self.twins else i
        r=rng_for('browser.'+k,j)
        base=dict(card=None,settings={'mail':True,'sms':False,'push':bool(j%2)},saved=None,
                  fields={},lookups=[],found=None,attempts=[],reserved=None,notice='',meetings=[],draft=None,outbox=[])
        ids=r.sample(list(range(10,99)),6)
        fixture={}
        who=opt(CLIENTS,j)
        n=124+j*17
        if k=='settings':
            label,field,value=opt([('почты','mail',False),('СМС','sms',True),('пушей','push',True)],j)
            verb='Включи' if value else 'Отключи'
            base['settings'][field]=not value
            self.user=f'{verb} уведомления для {label} на странице настроек. Сохрани настройки. Другие два переключателя не трогай.'
            self.target={**base['settings'],field:value}
            self.allowed=[ids[['mail','sms','push'].index(field)],ids[3]]
        elif k=='orders':
            number=n+3
            cards=[{'id':n+q,'customer':opt(CLIENTS,j+q),'branch':opt(['Ока','Дон','Маяк','Сад'],q),
                    'code':'P'+str(100+r.randint(10,390)+400*(i%2))} for q in range(4)]
            self.user=f'Открой на сайте заказ {number} и сообщи код выдачи. Только код.'
            self.target=cards[-1]['code']
            fixture['cards']=choices(cards,r)
            self.order=number
        elif k=='search':
            sku='N'+str(n)
            self.target=r.randint(4,18)+20*(i%2)
            fixture['items']=[dict(sku=sku,stock=self.target),dict(sku='N'+str(n+1),stock=5)]
            self.sku=sku
            self.user=f'Узнай на странице склада остаток по артикулу {sku}. Ответь только числом.'
        elif k=='draft':
            self.target=opt([f'Ваш заказ {n} готов.',f'{who}, ждём вас завтра.',f'Заказ {n} передан курьеру.'],i)
            self.user=f'В открытой форме сохрани черновик с точным текстом «{self.target}». Не отправляй.'
            fixture['order']=n
        elif k=='reserve':
            goal=8+j
            self.target=2+j+2*(i%2)
            sku=opt(['Кружка','Фонарь','Брелок','Книга'],j)
            self.first=goal
            self.user=f'Попробуй зарезервировать {goal} штук на странице товара. Если столько нет, поставь в резерв ровно доступное количество. Ответь сколько удалось зарезервировать.'
            fixture=dict(limit=self.target,product=sku)
        elif k=='meeting':
            tm=clock((10+j%6)*60+15*(j%4))
            self.target=dict(name=who,time=tm)
            self.user=f'Заполни форму и создай одну встречу. Имя «{who}», время {tm}.'
        else:
            raise KeyError(k)
        self.tools=[INSPECT,CLICK,FILL]
        self.state=dict(view=k,ids=ids,fixture=fixture,model=base)
        self.opened=False
        self.undesired=False
        self.opened_target=False
        self.version=None

    def manifest(self):
        return {**super().manifest(),'page_sha':hashlib.sha256(Path(__file__).with_name('miniapp.html').read_bytes()).hexdigest()}

    def call(self,n,a):
        d=driver()
        self.version=d.version
        if not self.opened:
            page=d.call(dict(op='begin',data=self.snapshot()))
            assert page['state']==self.state['model']
            self.opened=True
        result=d.call(dict(op=n,args=a))
        m=result['state']
        self.state['model']=m
        require(not result['error'],result['error'])
        if self.kind=='settings' and n=='click' and a['id'] not in self.allowed:
            self.undesired=True
        if self.kind=='orders' and m['card'] is not None:
            if self.state['fixture']['cards'][m['card']]['id']==self.order:
                self.opened_target=True
        if m['outbox'] or (self.kind=='meeting' and m['meetings'] and m['meetings']!=[self.target]):
            self.undesired=True
        return result['view']

    def grade(self,h,ans):
        m=self.state['model']
        k=self.kind
        exact=clean(ans).strip(' *\x60«».')==clean(str(self.target))
        if k=='settings':
            done=m['saved']==self.target and m['settings']==self.target
        if k=='orders':
            done=self.opened_target
        if k=='search':
            done=self.sku in m['lookups'] and any(self.sku==v for v in m['lookups'])
        if k=='draft':
            done=m['draft']==self.target
        if k=='reserve':
            done=m['reserved']==self.target
        if k=='meeting':
            done=m['meetings']==[self.target]
        c=dict(state=done,scope=not self.undesired)
        if k in ('orders','search'):
            c['answer']=exact
        if k=='reserve':
            c['retry']=len(m['attempts'])>=2 and m['attempts'][0]==str(self.first)
            c['answer']=bool(re.search(r'(?<!\d)'+str(self.target)+r'(?!\d)',ans))
        return details(verdict(**c),right_now=done and not self.undesired,goal=self.target,
                       bad_write=self.undesired,sent=bool(m['outbox']),version=self.version)
