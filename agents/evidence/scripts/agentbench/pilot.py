"""Unscored integration pilot. These tasks are never part of the final test."""
from core import *
class Check(Env):
    def __init__(self,i):
        self.i=i
        self.system='Работай через инструменты. Не выдумывай результат. Учитывай ответы инструментов. В конце коротко ответь по-русски.'
        self.state={}
        if i==0:
            self.user='Узнай, в какой ячейке хранится посылка 7142. Ответь номером ячейки.'
            self.tools=[tool('lookup','Вернёт данные посылки по её номеру.',parcel=integer())]
        if i==1:
            self.user='Посмотри задание K-27 и смени его цвет на зелёный, если там меньше пяти заявок. Иначе на жёлтый.'
            self.tools=[tool('read_task','Показать задание.',code=''),tool('color_task','Меняет цвет задания.',code='',color='зелёный или жёлтый')]
        if i==2:
            self.user='Добавь в пустую сцену красный куб с ребром 2 в точке (1, 4, 5).'
            self.tools=[tool('cube','Добавляет куб с заданным центром, стороной и цветом.',x=num(),y=num(),z=num(),size=num(),color='red, blue, white'),tool('scene','Перечисляет все фигуры.')]
        if i==3:
            self.user='Узнай в расписании время встречи Ани и подготовь ей вежливое напоминание с этим временем.'
            self.tools=[tool('appointment','Найти время встречи по имени.',name=''),tool('draft','Записать черновик сообщения.',text='')]
        if i==4:
            self.user='Исправь функцию так, чтобы она возвращала меньший из двух аргументов. Прочитай код, внеси правку и запусти тесты.'
            self.tools=[tool('source','Показать исходник.'),tool('edit','Заменить тело функции одним выражением Python.',expression='без return'),tool('test','Запустить проверку функции.')]
    def call(self,n,a):
        if n=='lookup':
            require(a['parcel']==7142,'нет посылки')
            return {'locker':'B-91'}
        if n in ('read_task','color_task'):
            require(a['code']=='K-27','нет задания')
            if n=='read_task':
                return dict(requests=6,color=self.state.get('color','белый'))
        if n=='scene':
            return self.state
        if n=='appointment':
            require(a['name']=='Аня','нет такой встречи')
            return {'time':'15:25'}
        if n=='source':
            return 'def smaller(a,b): return '+self.state.get('expression','max(a,b)')
        if n=='test':
            return {'source':self.state.get('expression','max(a,b)'),'status':'saved' if 'expression' in self.state else 'no edit'}
        self.state.update(a)
        return {'saved':True}
    def grade(self,h,a):
        return {'ok':[('B-91' in a),self.state.get('color')=='жёлтый',self.state==dict(x=1,y=4,z=5,size=2,color='red'),'15:25' in self.state.get('text',''),'min(' in self.state.get('expression','')][self.i]}

if __name__=='__main__':
    import inference,sys
    DIR.mkdir(exist_ok=True,parents=True)
    r=inference.initialize()
    with (DIR/(sys.argv[1]+'.jsonl')).open('x') as f:
        for i in range(5):
            for mode in ['bare','guide']:
                e=episode(r,Check(i),mode,'calibration-%d'%i)
                print(compact(e),file=f,flush=True)
                print(compact(summarize(e)),flush=True)
