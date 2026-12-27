"""A small Cartesian 3D editor. Its state is a scene, not text describing the scene."""
from shared import *

PALETTE = {'red':'#d95543','blue':'#397ad0','green':'#279966','yellow':'#efb735',
           'white':'#ecebe4','black':'#252d3a','purple':'#8761cb','orange':'#e98433',
           'gray':'#9ca7b2'}
NAMES = ['Atlas','Beryl','Colt','Delta','Eon','Flint','Gale','Hill','Ion','Jet','Kite','Lux','Muse','Nero','Onyx','Pike','Ray','Silk','Torn','Vega','Watt','Yang','Zen']
COLORS = dict(red='красный',blue='синий',green='зелёный',yellow='жёлтый',white='белый',
              black='чёрный',purple='фиолетовый',orange='оранжевый')
COLOR = 'red, blue, green, yellow, white, black, purple, orange, gray'

def box(x,y,z,sx,sy,sz,color):
    return dict(x=scalar(x),y=scalar(y),z=scalar(z),sx=scalar(sx),sy=scalar(sy),sz=scalar(sz),color=color)

def bounds(o):
    return [[o[k]-o['s'+k]/2,o[k]+o['s'+k]/2] for k in 'xyz']

def same_scene(expected,scene):
    return {n:eq(scene.get(n),obj) for n,obj in expected.items()}

ZOOM = tool('inspect_scene','Список объектов. x,y,z — центр, sx,sy,sz — полные размеры. Z направлена вверх.')
CREATE = tool('add_box','Добавить прямоугольный блок. x,y,z — центр, sx,sy,sz — полные размеры по осям. Z вверх.',
              name='уникальное имя',x=num(),y=num(),z=num(),sx=num(),sy=num(),sz=num(),color=COLOR)
MOVE = tool('move','Переместить центр существующего объекта в абсолютные координаты.',name='',x=num(),y=num(),z=num())
PAINT = tool('paint','Изменить только цвет существующего объекта.',name='',color=COLOR)

class Space(Env):
    family='space'
    kinds=('block','finish','translate','stack','gap','gate')
    levels=(1,1,2,2,3,3)
    twins=('translate','stack','gap')
    system='Ты работаешь в 3D-редакторе. Используй полные размеры и координаты центра. Сохрани всё, что не просили менять. '+BASE
    max_tokens=416

    def __init__(self,kind,i):
        self.kind=kind
        self.level=self.levels[self.kinds.index(kind)]
        j=i//2 if kind in self.twins else i
        rng=rng_for('space.'+kind,j)
        self.state={}
        self.goal={}
        labels=choices(NAMES,rng)
        u,v,w=labels[:3]
        c,d,e=choices(list(COLORS),rng)[:3]
        x,y,z=rng.randint(-4,5),rng.randint(-3,4),rng.randint(1,5)
        sx,sy,sz=[rng.randint(1,4) for _ in range(3)]
        color=COLORS[c]
        self.tools=[ZOOM,CREATE,MOVE,PAINT]
        self.prereq=False
        self.protected=set()
        if kind=='block':
            self.goal[u]=box(x,y,z,sx,sy,sz,c)
            self.user=opt([f'Добавь {color} блок {u}. Центр ({x}, {y}, {z}), размеры по X, Y, Z — {sx} × {sy} × {sz}.',
                           f'В пустой сцене нужен один {color} параллелепипед по имени {u} с размерами {sx}x{sy}x{sz}. Поставь центр в ({x}, {y}, {z}).'],i)
        if kind=='finish':
            t=[(u,box(-4,0,1,2,3,2,d)),(v,box(0,0,1,2,3,2,d)),(w,box(4,0,1,2,3,2,e))]
            self.state=dict(choices(t,rng))
            self.protected={v,w}
            self.goal=self.snapshot()
            self.goal[u]['color']=c
            self.user=opt([f'Перекрась {u} в {color}. Остальное сохрани.',f'Поменяй цвет только у объекта {u}. Нужен {color}.'],i)
        if kind=='translate':
            self.prereq=True
            self.state={u:box(x+2*(i%2),y,z+3*(i%2),2,2,2,d),v:box(-8,-5,1,1,1,2,c)}
            self.protected={v}
            self.goal=self.snapshot()
            axis=rng.choice('xyz')
            delta=rng.choice([-3,-2,2,4])
            self.goal[u][axis]+=delta
            self.user=f'Сдвинь {u} на {delta:+d} по оси {axis.upper()} от его текущего положения. Другие координаты, размеры и цвета не трогай.'
        if kind=='stack':
            self.prereq=True
            a=2*(1+rng.randrange(3)+i%2)
            s=rng.choice([1,2,3,4])
            self.state={v:box(x,y,a/2,6,6,a,d)}
            self.protected={v}
            self.goal=self.snapshot()
            self.goal[u]=box(x,y,a+s/2,s,s,s,c)
            self.user=f'Поставь {color} куб {u} с ребром {s} точно по центру верхней грани блока {v}. Нижняя грань куба должна касаться блока без зазора. Ось Z направлена вверх.'
        if kind=='gap':
            self.prereq=True
            lo=rng.randint(-7,-2)
            hi=lo+rng.choice([6,8])+2*(i%2)
            self.state={v:box(lo,y,2,2,2,4,d),w:box(hi,y,2,2,2,4,d)}
            self.protected={v,w}
            self.goal=self.snapshot()
            self.goal[u]=box((lo+hi)/2,y,2,hi-lo-2,2,4,c)
            self.user=f'Между блоками {v} и {w} есть зазор по X. Заполни его одним блоком {u} цвета {c} от грани до грани. Глубина, высота и центры по Y и Z как у соседей. Соседей не двигай.'
        if kind=='gate':
            dist=2*rng.randint(2,4)
            height=rng.choice([2,4,6])
            self.goal={'L':box(-dist/2,0,height/2,1,1,height,c),
                       'R':box(dist/2,0,height/2,1,1,height,c),
                       'Top':box(0,0,height+0.5,dist+1,1,1,d)}
            self.user=(f'Собери в пустой сцене арку из трёх блоков. Ось Z вверх, пол Z=0. Две стойки L слева и R справа цвета {c} с основанием 1×1 и высотой {height} стоят на полу, центры по X на расстоянии {dist} друг от друга, симметрия относительно X=0. '
                       f'Сверху положи перемычку Top цвета {d}, высота и глубина 1. Она касается стоек и накрывает их от края до края без выступов. Все центры по Y равны нулю.')
        self.initial=self.snapshot()
        self.bad=False
        assert self.user and self.goal and self.goal!=self.initial

    def call(self,n,a):
        if n=='inspect_scene':
            return self.snapshot()
        a=a.copy()
        name=a.pop('name')
        require(0<len(name)<=50,'недопустимое имя')
        if 'color' in a:
            require(a['color'] in PALETTE,'цвет не из палитры')
        for k in a:
            if k!='color':
                require(abs(a[k])<=100,'вне сцены')
                a[k]=scalar(a[k])
        if n=='add_box':
            require(name not in self.state,'имя уже занято')
            require(all(a[k]>0 for k in ('sx','sy','sz')),'размеры должны быть положительными')
            self.state[name]=a
        else:
            require(name in self.state,'объект не найден')
            if name in self.protected and any(self.state[name][k]!=v for k,v in a.items()):
                self.bad=True
            self.state[name].update(a)
        return {'ok':True,'name':name,'object':self.state[name].copy()}

    def grade(self,h,ans):
        seen=any(in_order(h,'inspect_scene',n) for n in ('move','add_box')) if self.prereq else True
        per=same_scene(self.goal,self.state)
        intact=all(eq(self.state.get(k),self.initial[k]) for k in self.protected)
        return details(verdict(geometry=eq(self.goal,self.state),lookup=seen,protected=intact and not self.bad),
                       matches=per,goal=self.goal,bad_write=self.bad or not intact,
                       right_now=eq(self.goal,self.state))
