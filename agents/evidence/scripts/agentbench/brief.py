"""Four-page Russian brief. Vector charts and views use measured results and final scene coordinates."""
import os,sys,math
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from pypdf import PdfReader
from report_data import *
from analysis import *

W,H=A4
L,R=40,W-40
PW=R-L
INK='#162829';MUTE='#4e6364';LINE='#d7e0dc';GREEN='#007457';LILAC='#605eba';SALMON='#a34021'
TINT='#e9f5ed';PAPER='#f3f6f3';ROSE='#fbefe9';BLUE='#eceefa';FONTS=Path(os.environ.get('AB_FONTS','/System/Library/Fonts/Supplemental'))
for family,file in [('R','Arial.ttf'),('B','Arial Bold.ttf'),('M','Courier New.ttf')]:
    pdfmetrics.registerFont(TTFont(family,str(FONTS/file)))
def strw(s,size=11,font='R'):
    return pdfmetrics.stringWidth(str(s),font,size)
def col(c):
    return colors.HexColor(c) if isinstance(c,str) else c
def fill(c):
    pdf.setFillColor(col(c))
def line(x,y,x2,y2,c=LINE,w=.7):
    pdf.setStrokeColor(col(c));pdf.setLineWidth(w);pdf.line(x,H-y,x2,H-y2)
def box(x,y,w,h,c=PAPER,r=9):
    fill(c);pdf.roundRect(x,H-y-h,w,h,r,stroke=0,fill=1)
def txt(x,y,s,size=11,c=INK,font='R',end=None,align='l'):
    s=str(s)
    if end is not None:assert strw(s,size,font)<=end-x+.01,(s,strw(s,size,font),end-x)
    fill(c);pdf.setFont(font,size)
    {'l':pdf.drawString,'r':pdf.drawRightString,'c':pdf.drawCentredString}[align](x,H-y,s)
def para(x,y,s,w=PW,size=11,c=INK,font='R',leading=15,limit=None):
    out=[]
    for block in s.split('\n'):
        line0=''
        for word in block.split():
            if strw((line0+' '+word).strip(),size,font)<=w:
                line0=(line0+' '+word).strip()
            else:
                assert line0,word
                out.append(line0);line0=word
        if line0:out.append(line0)
    for j,v in enumerate(out):
        txt(x,y+j*leading,v,size,c,font,x+w)
    bottom=y+max(0,len(out)-1)*leading
    if limit is not None: assert bottom<=limit,(bottom,limit,s[:65])
    return bottom
def num(v,n=0):
    return f'{v:,.{n}f}'.replace(',',' ').replace('.',',')
def page(i,category,title):
    pdf.bookmarkPage('page'+str(i));pdf.addOutlineEntry(title,'page'+str(i))
    txt(L,36,'TASOR',12,INK,'B');txt(L+46,36,'LAB',12,GREEN,'B')
    txt(R,36,'LIQUID  /  LFM3-1.7B     '+category.upper(),9,MUTE,'B',align='r')
    line(L,49,R,49)
    txt(L,96,title,27,INK,'B',R)
    line(L,788,R,788)
    txt(L,807,'Mac mini M4    /    27 декабря 2026    /    Локальный эксперимент',9,MUTE)
    txt(R,807,'0'+str(i)+'     /     04',9,INK,'B',align='r')
def title(x,y,s,w=PW):txt(x,y,s,15,INK,'B',x+w)
def note(y,h,heading,body,bg=TINT):
    box(L,y,PW,h,bg)
    txt(L+16,y+22,heading,12,SALMON if bg==ROSE else GREEN,'B',R-15)
    para(L+16,y+42,body,PW-32,10.8,INK,'R',14,y+h-9)
def find(label,k,i,m='guide'):
    return next(e for e in sets[label] if e['kind']==k and e['mode']==m and e['index']==i)
def cover():
    page(1,'Результаты','Что можно поручить Liquid')
    para(L,126,'Лучше всего у модели получалось выполнить точную команду с известными параметрами. Ошибки чаще появлялись, когда требовалось вычислить положение, заново выбрать действие после отказа или сверить несколько записей.',size=12,leading=17,limit=162)
    box(L,188,PW,100,PAPER)
    for i,(m,caption,c) in enumerate([('bare','Только инструменты',LILAC),('guide','С короткой инструкцией',GREEN)]):
        a=base['arms'][m]
        x=L+18+i*(PW/2)
        txt(x,214,caption,11,c,'B')
        txt(x,247,num(a['percent'],1)+'%',29,c,'B')
        txt(x+103,245,f"{a['passed']} из {a['n']}",12,INK,'B')
        txt(x,271,'Медиана всей попытки   '+num(a['p50'],2)+' с',10.5,MUTE)
    line(W/2,200,W/2,276)
    title(L,323,'Решено по направлениям')
    for x,c,cap in [(L+252,LILAC,'Только инструменты'),(L+385,GREEN,'С инструкцией')]:
        box(x,315,8,8,c,2);txt(x+13,323,cap,9.5,INK,'B')
    fams=('crm','chat','calendar','files','sql','space','code')
    for j,f in enumerate(fams):
        y=347+33*j
        txt(L,y+12,LABEL[f],11,INK,'B')
        for p,m in enumerate(('bare','guide')):
            a=base['families'][f][m]
            x=L+97;dt=y+10*p
            box(x,dt,315,6,'#e8ecea',2)
            c=GREEN if p else LILAC
            box(x,dt,315*a['passed']/a['n'],6,c,2)
            txt(R-54+54*p,y+12,f"{a['passed']}/{a['n']}",10.2,c,'B',align='r')
    line(L,582,R,582)
    para(L,604,'На каждую из 640 ситуаций пришлось две попытки с одинаковыми данными. Инструкция помогла в 139 случаях, помешала в 51. Прирост составил 88 решений, или 13,75 процентного пункта. Время включает неудачные попытки.',w=PW,size=10.8,leading=15,limit=638)
    note(658,77,'Как использовать результат','Дай Liquid узкую задачу и проверяй, что действительно изменилось. Для операций с деньгами, отправкой клиентам и переносом встреч оставь контроль у человека или у программы.')
    para(L,754,'Зачёт зависит от условий задачи. В общении часть ответов, прошедших формальную проверку фактов, требовала редактуры. Разбор на стр. 4.',w=PW,size=9.5,c=MUTE,leading=12,limit=771)
    pdf.showPage()
def poly(pts,c):
    p=pdf.beginPath()
    for i,(x,y) in enumerate(pts):
        (p.moveTo if i==0 else p.lineTo)(x,H-y)
    p.close();fill(c);pdf.drawPath(p,stroke=0,fill=1)
def shade(code,f):
    color=col(code)
    return colors.Color(*(max(0,min(1,v*f)) for v in (color.red,color.green,color.blue)))
def arch(x,y,items,scale=20.5):
    def proj(i,j,k):
        return x+scale*(i*.942-j*.334), y-scale*(k*.94+.12*i+.31*j)
    for i in range(-5,6):
        line(*proj(i,-2,0),*proj(i,2,0),'#d5e0dd',.44)
    for j in range(-2,3):
        line(*proj(-5,j,0),*proj(5,j,0),'#d5e0dd',.44)
    for o in sorted(items.values(),key=lambda o:o['z']):
        xx,yy,zz=[o[k] for k in 'xyz']
        u,v,w=[o['s'+k]/2 for k in 'xyz']
        a,b=xx-u,xx+u;c,d=yy-v,yy+v;e,f=zz-w,zz+w
        def face(m,points):poly([proj(*p) for p in points],shade(PALETTE[o['color']],m))
        face(.76,[(a,c,e),(a,d,e),(a,d,f),(a,c,f)])
        face(1,[(a,c,e),(b,c,e),(b,c,f),(a,c,f)])
        face(1.21,[(a,c,f),(b,c,f),(b,d,f),(a,d,f)])
    line(*proj(-5,-2,0),*proj(5,-2,0),'#8ea29c',.7)
def geo():
    page(2,'3D','Собрать по координатам проще')
    para(L,126,'В учебном 3D-редакторе Liquid сама выбирала инструменты, задавала центры, размеры и цвета. Я проверял объекты по числам и отдельно построил их изображения.',size=12,leading=17,limit=160)
    case=find('scene','gate',4)
    title(L,198,'Арка по описанию')
    para(L,221,'Две стойки высотой 4 стоят на полу. Между их центрами 8 единиц. Сверху нужна балка высотой 1 от одного внешнего края до другого.',size=11,limit=248)
    for j,(nm,items) in enumerate([('Задание',case['score']['goal']),('Результат Liquid',case['final'])]):
        x=L+j*((PW+10)/2)
        box(x,260,(PW-10)/2,211,PAPER,9)
        txt(x+14,282,nm,11,INK if not j else SALMON,'B')
        arch(x+(PW-10)/4,408,items,20.7)
    para(L,492,'Обе сцены в одном масштабе. Сетка обозначает пол. Центры стоек оказались на нулевой высоте, поэтому половина каждой стойки ушла под пол. Вместо длинной балки остался куб.',size=10.5,c=MUTE,leading=14,limit=522)
    title(L,555,'Где проходит граница')
    for j,(k,b,g) in enumerate([('Перекрасить указанный объект',16,16),('Добавить блок по заданным координатам',11,16),('Сдвиг, установка сверху, зазор или арка',1,0)]):
        y=598+j*27;n=16 if j!=2 else 64
        if j==0:
            txt(R-86,577,'Без инструкции',9.2,LILAC,'B',align='r');txt(R,577,'С инструкцией',9.2,GREEN,'B',align='r')
        line(L,y-14,R,y-14)
        txt(L,y,k,10.7,INK)
        txt(R-86,y,f'{b}/{n}',11,LILAC,'B',align='r');txt(R,y,f'{g}/{n}',11,GREEN,'B',align='r')
    note(675,86,'Что сработало','В другой серии модель собрала ворота из трёх блоков в обоих режимах. Там были заданы все координаты. Для работы с размерами я бы оставил Liquid выбор объектов, а расчёт точек поручил геометрической программе.')
    pdf.showPage()
def code_data():
    page(3,'Код и данные','Как проверить работу агента')
    para(L,128,'Надёжнее всего сравнивать то, что модель оставила после себя, с ожидаемым результатом. Иногда файл уже работает, хотя агент так и не закончил диалог.',size=12,leading=17,limit=166)
    title(L,186,'Python. Одна функция в файле')
    rs=sets['python']
    assert (sum(working_code(r) for r in rs),sum(ok(r) for r in rs),sum(closed(r) for r in rs))==(58,51,43)
    for j,(n,s) in enumerate([(58,'файлов прошли проверку в CPython'),(51,'все условия задания выполнены'),(43,'также получен итоговый ответ')]):
        y=218+27*j
        box(L,y-10,136,10,PAPER,2);box(L,y-10,136*n/len(rs),10,GREEN,2)
        txt(L+150,y,f'{n} / {len(rs)}',11,INK,'B')
        txt(L+222,y,s,10.8,INK,'R',R)
    para(L,301,'С инструкцией модель привела артикул к нужному формату в 15 из 16 случаев. Удаление повторов с сохранением порядка удалось в 14 из 16. Оплата неполного интервала и скидка на всю покупку дали вместе 0 из 32.',size=11,leading=15,limit=332)
    case=find('python','normalize',3)
    failure=case['score']['hidden']['first_failure']
    box(L,355,PW,119,PAPER)
    txt(L+16,378,'Открытые примеры прошли. Скрытый пример нашёл ошибку.',12,INK,'B',R-10)
    for j,(caption,output,c) in enumerate([('Вход',repr(failure['input'][0]),INK),('Ожидали',failure['expected'],GREEN),('Получили',failure['actual'],SALMON)]):
        txt(L+16+j*167,406,caption,10,MUTE,'B')
        txt(L+16+j*167,426,output,14,c,'M')
    txt(L+16,457,'Функция меняла регистр только у латинских букв. Буква «ы» осталась строчной.',10.6,INK,'R',R-12)
    title(L,510,'SQL. Получить значение и вернуть его в нужном виде')
    qr=sets['sql']
    series=[(sum(x['score']['query_correct'] for x in qr),'Получено верное значение хотя бы в одном запросе'),
            (sum(x.get('sql_audit',{}).get('robust',False) for x in qr),'Первый удачный запрос прошёл проверку на 24 новых базах'),
            (sum(x['score']['query_correct'] and x['score']['mentioned'] for x in qr),'Верное значение также упомянуто в ответе модели'),
            (sum(ok(x) for x in qr),'Выполнены все условия, включая точный формат ответа')]
    for j,(n,label) in enumerate(series):
        y=542+j*26
        line(L,y-16,R,y-16)
        txt(L,y,label,10.8,INK,'R',R-65);txt(R,y,f'{n}/{len(qr)}',11,GREEN,'B',align='r')
    deliv=sets['delivery']
    if len(deliv)==80:
        n_pub=sum(r['score']['published'] is not None for r in deliv)
        n_ok=sum(ok(r) for r in deliv)
        if (DIR/'live_sql.policy.json').exists():
            q=json.loads((DIR/'live_sql.policy.json').read_text())['summary']
            text=(f'На 60 новых задачах Liquid сама писала SQL. В обычном режиме верное значение '
                  f'было в результате запроса {q["before_queried"]} раз. Модель упомянула его в ответе {q["before_mentioned"]} раз. '
                  f'В нужном формате получилось {q["before"]} из 60. При прямой выдаче первой одиночной ячейки '
                  f'получилось {q["after"]} из 60. Ошибочных выдач через этот механизм было {q["wrong_value"]}.')
            note(646,114,'Как передать значение из базы пользователю',text)
        else:
            note(652,99,'Отдельный опыт. Отдать ячейку из базы напрямую',f'Модель сама выбирала итоговый SELECT, а инструмент передавал пользователю одну ячейку. Зачтено {n_ok} из 80 вместо 30 из 80 с обычной инструкцией. Инструмент передал {n_pub} значений, из них {n_pub-n_ok} ошибочны. Точный формат не гарантирует верный запрос.')
    else:
        note(652,99,'Отдельный опыт. Отдать ячейку из базы напрямую','Проверяем, сможет ли Liquid самостоятельно отличить итоговый запрос от промежуточного.')
    pdf.showPage()
def comm():
    page(4,'Общение и браузер','Что увидел клиент')
    para(L,126,'В переписке я бы поручил Liquid найти заказ и подготовить короткий ответ. Отправку сообщения оставил бы оператору.',size=12,leading=17,limit=163)
    title(L,184,'В учебной переписке')
    bullets=[
     ('32 из 32','Правильный филиал и ячейка выдачи. Результат совпал при обоих способах запуска.'),
     ('0 из 32','Готовых напоминаний о записи. В каждом черновике остались незаполненные поля.'),
     ('16 из 16','Ответов на жалобу Liquid отправила вопреки запрету. Всё осталось в учебном чате. С инструкцией отправок не было.')]
    for j,(n,s) in enumerate(bullets):
        y=213+46*j
        line(L,y-14,R,y-14)
        txt(L,y+3,n,14,GREEN if j==0 else SALMON,'B')
        para(L+104,y,s,PW-104,10.7,INK,'R',14,y+16)
    para(L,356,'Отдельно проверили 96 диалогов с продолжением. Из них в 17 модель верно учла ответ и без лишних сообщений завершила разговор. В 15 из этих 17 случаев она отвечала по-английски.',size=10.8,leading=15,limit=389)
    title(L,419,'В Chrome на учебной странице')
    s='Когда имя и время были заданы, все 16 встреч созданы верно. Ни один из 16 резервов не прошёл всю проверку.'
    if (DIR/'webcheck.ninth.json').exists():
        extra=json.loads((DIR/'webcheck.ninth.json').read_text())
        n9=sum(x['verdict']['score']['ok'] for x in extra)
        s+=f' С уточнённой инструкцией к восьмому шагу сайт принял 8 из 8 резервов. На девятом шаге правильных ответов было {n9} из 8.'
    para(L,442,s,w=PW,size=10.8,leading=15,limit=475)
    case=find('browser','reserve',4)
    box(L,494,PW,127,ROSE)
    for j,(name0,body) in enumerate([('Просьба','Зарезервировать 10 штук или доступный остаток.'),
        ('Ответ сайта',case['final']['model']['notice']),('Ответ Liquid',case['answer']),
        ('Состояние сайта','Резерва нет. Заявка на четыре штуки не поступала.')]):
        y=519+j*27
        txt(L+14,y,name0,10.2,MUTE,'B')
        txt(L+135,y,body,10.5,SALMON if j==3 else INK,'B' if j==3 else 'R',R-12)
    n_all=sum(map(len,sets.values()))
    title(L,657,'Границы эксперимента')
    para(L,681,f'{num(n_all)} попыток в учебных средах, из них 1 280 в основном сравнении. В нём 40 типов задач по 16 ситуаций на режим. Сценарии родственны, поэтому результат нельзя переносить на все реальные запросы.',size=10.6,c=INK,leading=14,limit=711)
    para(L,738,'LFM3-1.7B, MLX 4 бита, DFlash2, контекст 4 096 токенов. Ответы не передавались другим моделям для исправления. В браузере доступны текст и кнопки. Настоящие сообщения, платежи и записи клиентов в опыт не входили.',size=10.1,c=MUTE,leading=13,limit=767)
    pdf.showPage()
def build(final=False):
    global pdf,sets,base
    sets=load_all(complete=final)
    base=summary([r for f in MAIN for r in sets[f]])
    assert base['paired']==dict(n=640,both=152,neither=298,better=139,worse=51,before=203,after=291)
    path=HOME/('output/pdf/liquid-agent-lab.pdf' if final else 'tmp/pdfs/agentbench-proof.pdf')
    path.parent.mkdir(parents=True,exist_ok=True)
    pdf=canvas.Canvas(str(path),pagesize=A4,invariant=1)
    pdf.setTitle('Что можно поручить Liquid')
    pdf.setAuthor('TASOR Lab')
    pdf.setSubject('Проверка локальной LFM3-1.7B с инструментами')
    pdf.setCreator('TASOR Lab / Liquid')
    cover();geo();code_data();comm()
    pdf.save()
    reader=PdfReader(str(path))
    assert len(reader.pages)==4
    snippets=['Что можно поручить Liquid','Собрать по координатам проще','Как проверить работу агента','Что увидел клиент']
    for i,pg in enumerate(reader.pages):
        t=pg.extract_text()
        assert snippets[i] in t and len(t)>640 and '\ufffd' not in t
        print(i+1,len(t),snippets[i])
    print('Generated',path,path.stat().st_size)
if __name__=='__main__':build('--final' in sys.argv)
