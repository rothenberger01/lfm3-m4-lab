"""Twelve independent briefs with a minimal, generic primitive editor. No modeling macros."""
import itertools
from shared import *
from space import PALETTE,COLOR

SHOW=tool('inspect_scene','Показывает объекты. Ось Z вверх. Позиция — центр, размер — полная ширина, глубина и высота.')
ADD=tool('add_mesh','Создать одну фигуру. Ось Z вверх, у конуса основание снизу. Позиция задаёт центр габаритов.',
         name='произвольное уникальное имя',shape='box, sphere, cylinder или cone',position='x,y,z через запятую',size='ширина,глубина,высота через запятую',color=COLOR)
MOVE=tool('move_mesh','Изменить абсолютное положение центра объекта.',name='',position='x,y,z через запятую')
REMOVE=tool('remove_mesh','Убрать объект из сцены по имени.',name='')

def vec(text):
    parts=text.strip(' ()[]').split(',')
    require(len(parts)==3,'ожидались три числа через запятые')
    try:
        xs=[float(x.strip()) for x in parts]
    except (ValueError,OverflowError):
        raise Reject('нужны числа')
    require(all(math.isfinite(x) and abs(x)<=100 for x in xs),'вне сцены')
    return [scalar(x) for x in xs]

def item(shape,c,p,sz):
    return dict(shape=shape,color=c,x=p[0],y=p[1],z=p[2],sx=sz[0],sy=sz[1],sz=sz[2])

def cube(c,x,y,z,s):
    return item('box',c,[x,y,z],[s]*3)

def ball(c,x,y,z,d):
    return item('sphere',c,[x,y,z],[d]*3)

def cyl(c,x,y,z,d,h):
    return item('cylinder',c,[x,y,z],[d,d,h])

def cone(c,x,y,z,d,h):
    return item('cone',c,[x,y,z],[d,d,h])

BRIEFS={
 'planet':(1,'Создай синюю сферу диаметром 4 с центром в (0, 0, 2).',[ball('blue',0,0,2,4)]),
 'drum':(1,'Нужен жёлтый цилиндр. Центр (2, -1, 3), габариты (4, 4, 6).',[cyl('yellow',2,-1,3,4,6)]),
 'pair':(1,'Поставь красный куб с ребром 2 в центр (-2, 0, 1) и синий шар диаметром 2 в (2, 0, 1).',[cube('red',-2,0,1,2),ball('blue',2,0,1,2)]),
 'beacon':(1,'Две детали. Оранжевый цилиндр размером (4,4,1) с центром (0,0,0.5). Жёлтый конус размером (3,3,5) с центром (0,0,3.5).',[cyl('orange',0,0,.5,4,1),cone('yellow',0,0,3.5,3,5)]),
 'lights':(1,'Три шара диаметром 1, у каждого X и Y равны 0. Красный с центром Z=5, жёлтый Z=3, зелёный Z=1.',[ball('red',0,0,5,1),ball('yellow',0,0,3,1),ball('green',0,0,1,1)]),
 'portal':(1,'Из трёх блоков собери ворота. Два синих блока размерами (1,1,4) с центрами (-2,0,2) и (2,0,2), один белый размерами (5,1,1) с центром (0,0,4.5).',[item('box','blue',[x,0,2],[1,1,4]) for x in (-2,2)]+[item('box','white',[0,0,4.5],[5,1,1])]),
 'snowman':(2,'Два белых шара диаметром 4 и 2 образуют снеговика. Большой стоит на полу Z=0, маленький касается большого сверху, оба на оси Z. Ничего больше.',[ball('white',0,0,2,4),ball('white',0,0,5,2)]),
 'tree':(2,'Собери ёлку на оси Z. Коричневого цвета нет, нужен оранжевый ствол-цилиндр диаметром 1 высотой 2 на полу Z=0. На ствол поставь зелёный конус диаметром 4 высотой 6, основанием точно на верх ствола.',[cyl('orange',0,0,1,1,2),cone('green',0,0,5,4,6)]),
 'podium':(2,'На полу Z=0 стоят три соприкасающихся блока глубиной и шириной 2, Y=0. В середине на X=0 жёлтый высотой 4, слева серый высотой 2, справа оранжевый высотой 1.',[item('box','yellow',[0,0,2],[2,2,4]),cube('gray',-2,0,1,2),item('box','orange',[2,0,.5],[2,2,1])]),
 'lamp':(3,'Лампа из трёх деталей на оси Z. Поставь на пол Z=0 чёрное цилиндрическое основание диаметром 4 высотой 1. На нём серая стойка-цилиндр диаметром 1 высотой 4. Сверху положи жёлтый шар диаметром 3. Зазоров и пересечений быть не должно.',[cyl('black',0,0,.5,4,1),cyl('gray',0,0,3,1,4),ball('yellow',0,0,6.5,3)]),
 'column':(3,'Собери башню на оси Z снизу вверх без зазоров. На полу Z=0 синий куб с ребром 4. Выше белый цилиндр того же диаметра, высота 2. Завершает башню красный конус диаметром 4 высотой 3.',[cube('blue',0,0,2,4),cyl('white',0,0,5,4,2),cone('red',0,0,7.5,4,3)]),
 'cross':(3,'Сделай крест из пяти кубиков с ребром 1. Центральный красный с центром в (0,0,0.5). По соседству в плоскости XY поставь четыре белых кубика той же высоты, каждый касается полной боковой грани красного.',[cube('red',0,0,.5,1)]+[cube('white',x,y,.5,1) for x,y in [(0,1),(0,-1),(1,0),(-1,0)]])
}

def hits(goal,objects,ignore=()):
    def same(a,b):
        return all(eq(a[k],b.get(k)) for k in a if k not in ignore)
    pool=list(objects)
    score=0
    for want in goal:
        found=next((v for v in pool if same(want,v)),None)
        if found is not None:
            pool.remove(found)
            score+=1
    return score

class Studio(Env):
    family='studio'
    kinds=tuple(BRIEFS)
    twins=()
    system=('Ты работаешь в 3D-редакторе. Используй инструменты для реальной сборки. '
            'Задавай положение центра и полные размеры. Z вверх. Не добавляй украшений. Сверь сцену с просьбой, в конце коротко ответь.')
    max_tokens=640
    max_turns=8
    max_calls=10

    def __init__(self,k,i):
        assert i==0
        self.kind=k
        self.level,self.user,self.goal=BRIEFS[k]
        self.tools=[SHOW,ADD,MOVE,REMOVE]
        self.state={}

    def manifest(self):
        return {**super().manifest(),'goal_sha':digest(self.goal)}

    def call(self,n,a):
        if n=='inspect_scene':
            return self.snapshot()
        k=a['name']
        require(0<len(k)<=56,'недопустимое имя')
        if n=='add_mesh':
            require(k not in self.state,'объект с этим именем уже существует')
            require(a['shape'] in ('box','sphere','cone','cylinder') and a['color'] in PALETTE,'неизвестная фигура или цвет')
            center=vec(a['position'])
            dims=vec(a['size'])
            require(min(dims)>0,'размер должен быть положительным')
            self.state[k]=item(a['shape'],a['color'],center,dims)
        elif n=='remove_mesh':
            require(k in self.state,'нет объекта')
            del self.state[k]
        elif n=='move_mesh':
            require(k in self.state,'нет объекта')
            self.state[k].update(zip('xyz',vec(a['position'])))
        return dict(ok=True,name=k,count=len(self.state))

    def grade(self,h,ans):
        objs=list(self.state.values())
        p=hits(self.goal,objs)
        geo=hits(self.goal,objs,('color',))
        yes=len(objs)==len(self.goal)==p
        return details(verdict(count=len(objs)==len(self.goal),objects=p==len(self.goal)),right_now=yes,
                       precise=p,geometry_no_color=geo,bad_write=False,goal={'ref'+str(j):o for j,o in enumerate(self.goal)})
