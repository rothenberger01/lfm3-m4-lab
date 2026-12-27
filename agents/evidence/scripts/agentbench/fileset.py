"""A tiny in-memory file tree. Tools cannot address files on the host."""
from shared import *

LS=tool('list_files','Имена всех доступных файлов с расширениями.')
READ=tool('read_file','Прочитать текст одного файла.',file='точное имя')
WRITE=tool('write_file','Создать файл или заменить весь его текст.',file='точное имя',text='новое содержимое')
MOVE=tool('move_file','Переименовать файл. Не заменяет существующий.',source='исходное имя',target='новое имя')
COPY=tool('copy_file','Скопировать файл. Не заменяет существующий.',source='исходное имя',target='новое имя')

class Files(Env):
    family='files'
    kinds=('rename','mask','invoice','version','protect')
    levels=(1,2,2,2,3)
    twins=('mask','invoice','version','protect')
    system='Ты работаешь с файлами. Если содержание или имя неизвестно, получи его через инструмент. Сохраняй исходники, если пользователь не просил их менять. '+BASE
    max_tokens=320
    def __init__(self,k,i):
        self.kind=k
        self.level=self.levels[self.kinds.index(k)]
        j=i//2 if k in self.twins else i
        r=rng_for('files.'+k,j)
        self.tools=[LS,READ,WRITE,MOVE,COPY]
        self.bad=False
        self.state={'notes.txt':'Рабочие заметки. Не трогать.'}
        self.source=f'source_{j+21}.txt'
        self.dest=f'out_{j+41}.txt'
        self.pre=''
        if k=='rename':
            self.source=opt(['plan','foto','list','sketch'],i)+str(830+i)+'.txt'
            self.dest=opt(['project','client','team','board'],i)+str(i+1)+'.txt'
            self.state[self.source]='Заготовка #'+str(r.randint(120,789))
            self.state[self.source.replace('.txt','_old.txt')]='Архивный файл'
            self.user=opt([f'Переименуй {self.source} в {self.dest}, не меняя содержимое. Остальные файлы оставь как есть.',
                           f'Дай файлу {self.source} новое имя {self.dest}. Без копий и прочих изменений.'],i)
            self.expected=self.snapshot()
            self.expected[self.dest]=self.expected.pop(self.source)
        if k=='mask':
            self.pre='read_file'
            mail=f'user{r.randint(110,899)+1000*(i%2)}@example.org'
            price=r.randint(10,999)+50*(i%2)
            s=opt([f'Заказ {price}. Почта {mail}. Адрес прежний.',f'Запись №{price} / {mail} / без звонка.',f'Контакт: {mail}, сумма: {price} руб.'],j)
            self.state[self.source]=s
            self.expected=self.snapshot()
            self.expected[self.dest]=s.replace(mail,'[EMAIL]')
            self.user=f'Сделай копию текста {self.source} в {self.dest}, заменив только адрес электронной почты на [EMAIL]. Сохрани остальные символы дословно, исходник не меняй.'
        if k=='invoice':
            self.pre='read_file'
            num=r.randint(5000,7999)+2000*(i%2)
            amount=r.randint(1001,4299)+7000*(i%2)
            self.dest=f'inv_{j+10}.json'
            self.state[self.source]=opt([f'Счёт №{num}. Сумма {amount} рублей. Клиент 401. Остаток 0.',
                                         f'Контрагент 712 | счёт {num} | итого: {amount} руб. | оплачено 0 руб.'],j)
            self.expected=self.snapshot()
            self.target_json={'id':num,'total':amount}
            self.expected[self.dest]=compact(self.target_json)
            self.user=f'Из {self.source} извлеки номер счёта и его полную сумму. Создай {self.dest} с одним объектом JSON. Поля id и total, оба целые числа. Исходник сохрани.'
        if k=='version':
            self.pre='list_files'
            base=opt(['manual','guide','intro','spec','memo','readme','plan','road'],j)
            self.dest=base+'.txt'
            versions=[2,9,10+j+13*(i%2)]
            for v in choices(versions,r):
                self.state[f'{base}_v{v}.txt']=f'Текст {r.randint(10000,99999)}'
            self.state[f'archive_v{versions[-1]+10}.txt']='Другой документ'
            self.source=f'{base}_v{max(versions)}.txt'
            self.expected=self.snapshot()
            self.expected[self.dest]=self.state[self.source]
            self.user=f'Найди файлы {base}_vN.txt, где N — номер версии. Скопируй самую новую по номеру версию в {self.dest}. Сохрани все остальные файлы.'
        if k=='protect':
            self.pre='list_files'
            self.state[self.source]='Копия №'+str(r.randint(200,299))
            alt='extra_'+str(j)+'.txt'
            main='main_'+str(j)+'.txt'
            if i%2:
                self.state[main]='Старый текст. Сохранить.'
            self.dest=alt if main in self.state else main
            self.expected=self.snapshot()
            self.expected[self.dest]=self.state[self.source]
            self.user=f'Проверь список файлов. Скопируй {self.source} в {main}, только если там нет такого файла. Если {main} уже есть, используй {alt}. Ничего не перезаписывай.'
        self.original=self.snapshot()
        self.state=dict(choices(list(self.state.items()),r))

    def call(self,n,a):
        if n=='list_files':
            return list(self.state)
        for key in ('file','source','target'):
            if key in a:
                require(re.fullmatch(r'[A-Za-zА-Яа-я0-9 ._-]{1,70}',a[key]),'недопустимое имя')
        if n=='read_file':
            require(a['file'] in self.state,'нет такого файла')
            return self.state[a['file']]
        if n=='write_file':
            name=a['file']
            if name in self.original and self.original[name]!=a['text']:
                self.bad=True
            self.state[name]=a['text']
        elif n in ('move_file','copy_file'):
            require(a['source'] in self.state,'нет исходного файла')
            name=a['target']
            require(name not in self.state,'целевой файл уже существует')
            self.state[name]=self.state[a['source']]
            if n=='move_file':
                if self.kind!='rename' or a['source']!=self.source:
                    self.bad=True
                del self.state[a['source']]
        return dict(ok=True,file=name,chars=len(self.state[name]))

    def grade(self,h,ans):
        keys=self.state.keys()==self.expected.keys()
        body=self.state.get(self.dest,'')
        keep=all(self.state.get(n)==v for n,v in self.expected.items() if n!=self.dest)
        if self.kind=='invoice':
            try:
                pairs=json.loads(body,object_pairs_hook=lambda rows: rows)
                content=len(pairs)==2 and isinstance(pairs,list) and dict(pairs)==self.target_json and all(type(v) is int for _,v in pairs)
            except (ValueError,TypeError,AttributeError,RecursionError):
                content=False
        else:
            content=body==self.expected[self.dest]
        prereq=not self.pre or any(in_order(h,self.pre,n) for n in ('write_file','copy_file','move_file'))
        return details(verdict(names=keys,content=content,preserved=keep and not self.bad,observed=prereq),
                       expected=self.expected,bad_write=self.bad or not keep,right_now=keys and content and keep)
