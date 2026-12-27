"""Small glTF 2.0 writer. No generative rendering. All positions come from saved tool state."""
from shared import *
from space import PALETTE,bounds
from math import pi,sin,cos,sqrt
import struct
import itertools

def cross(a,b):
    return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
def diff(a,b):
    return tuple(x-y for x,y in zip(a,b))
def dot(a,b):
    return sum(x*y for x,y in zip(a,b))
def norm(a):
    d=sqrt(dot(a,a))
    return tuple(x/d for x in a)
def gl(axis):
    return (axis[0],axis[2],-axis[1])

def triangles(obj,steps=32):
    shape=obj.get('shape','box')
    points=[]
    def tri(a,b,c):
        n=cross(diff(b,a),diff(c,a))
        if dot(n,n)<1e-18:
            return
        if dot(n,a)<0:
            b,c=c,b
        points.append([a,b,c])
    def quad(a,b,c,d):
        tri(a,b,c)
        tri(a,c,d)
    if shape=='box':
        for k in range(3):
            for sign in [-1,1]:
                v=[]
                for a,b in [(-1,-1),(-1,1),(1,1),(1,-1)]:
                    p=[0]*3
                    p[k]=sign
                    p[(k+1)%3]=a
                    p[(k+2)%3]=b
                    v.append(p)
                quad(*v)
    if shape in ('sphere','cylinder','cone'):
        def ring(i,z,r=1.):
            theta=2*pi*i/steps
            return [cos(theta)*r,sin(theta)*r,z]
        for i in range(steps):
            if shape=='sphere':
                def on(i,j):
                    angle=pi*j/(steps//2)-pi/2
                    return ring(i,sin(angle),cos(angle))
                for j in range(steps//2):
                    quad(on(i,j),on(i+1,j),on(i+1,j+1),on(i,j+1))
            else:
                tri([0,0,-1],ring(i,-1),ring(i+1,-1))
                if shape=='cylinder':
                    tri([0,0,1],ring(i,1),ring(i+1,1))
                    quad(ring(i,-1),ring(i+1,-1),ring(i+1,1),ring(i,1))
                else:
                    tri(ring(i,-1),ring(i+1,-1),[0,0,1])
    assert points,shape
    def scale(p):
        return tuple(obj[k]+p[ix]*obj['s'+k]/2 for ix,k in enumerate('xyz'))
    return [[scale(p) for p in tri] for tri in points]

def rgb(hexstr):
    def linear(v):
        x=v/255.
        return x/12.92 if x<=.04045 else ((x+.055)/1.055)**2.4
    return [linear(c) for c in bytes.fromhex(hexstr[1:])]+[1.]

def pad(data,s=b'\0'):
    return data+s*((-len(data))%4)

def chunk(kind,data):
    return struct.pack('<I4s',len(data),kind)+data

def export(scene):
    doc=dict(asset={'version':'2.0','generator':'Liquid TASOR Lab · native tool scenes'},
        scene=0,scenes=[{'nodes':[]}],nodes=[],materials=[],meshes=[],accessors=[],bufferViews=[])
    binary=bytearray()
    colored={}
    def attrib(vs,position=False):
        start=len(binary)
        for p in vs:
            binary.extend(struct.pack('<fff',*p))
        doc['bufferViews'].append(dict(buffer=0,byteOffset=start,byteLength=len(binary)-start,target=34962))
        entry=dict(bufferView=len(doc['bufferViews'])-1,componentType=5126,count=len(vs),type='VEC3')
        if position:
            entries=list(struct.iter_unpack('<fff',binary[start:]))
            entry['min']=list(map(min,zip(*entries)))
            entry['max']=list(map(max,zip(*entries)))
        doc['accessors'].append(entry)
        return len(doc['accessors'])-1
    for idx,(name,obj) in enumerate(scene.items()):
        col=obj['color']
        if col not in colored:
            colored[col]=len(doc['materials'])
            doc['materials'].append(dict(name=col,pbrMetallicRoughness=dict(
                    baseColorFactor=rgb(PALETTE[col]),metallicFactor=0.,roughnessFactor=.75)))
        positions=[]
        normals=[]
        for tri in triangles(obj):
            a,b,c=map(gl,tri)
            n=norm(cross(diff(b,a),diff(c,a)))
            normals.extend([n,n,n])
            positions.extend([a,b,c])
        doc['scenes'][0]['nodes'].append(idx)
        doc['nodes'].append(dict(name=name,mesh=idx))
        primitive=dict(mode=4,material=colored[col],attributes=dict(POSITION=attrib(positions,True),NORMAL=attrib(normals)))
        doc['meshes'].append(dict(name=name,primitives=[primitive]))
    doc['buffers']=[dict(byteLength=len(binary))]
    body=chunk(b'JSON',pad(compact(doc).encode(),b' '))+chunk(b'BIN\0',pad(bytes(binary)))
    return struct.pack('<4sII',b'glTF',2,len(body)+12)+body

def verify(blob,scene):
    magic,version,n=struct.unpack_from('<4sII',blob)
    assert magic==b'glTF' and version==2 and n==len(blob)
    size,tt=struct.unpack_from('<I4s',blob,12)
    assert tt==b'JSON'
    doc=json.loads(blob[20:20+size])
    length,kind=struct.unpack_from('<I4s',blob,20+size)
    assert kind==b'BIN\0'
    data=blob[28+size:]
    assert len(data)==length==doc['buffers'][0]['byteLength']
    assert len(doc['nodes'])==len(scene)==len(doc['meshes'])
    ntri=0
    for node in doc['nodes']:
        obj=scene[node['name']]
        prim=doc['meshes'][node['mesh']]['primitives'][0]
        assert doc['materials'][prim['material']]['name']==obj['color']
        def get(field):
            acc=doc['accessors'][prim['attributes'][field]]
            view=doc['bufferViews'][acc['bufferView']]
            start=view['byteOffset']
            assert view['byteLength']==acc['count']*12
            vals=list(struct.iter_unpack('<fff',data[start:start+view['byteLength']]))
            if field=='POSITION':
                assert acc['min']==list(map(min,zip(*vals))) and acc['max']==list(map(max,zip(*vals)))
            return vals
        positions=get('POSITION')
        normals=get('NORMAL')
        assert len(positions)==len(normals) and len(positions)%3==0
        xyz=[(x,-z,y) for x,y,z in positions]
        dims=[[min(a),max(a)] for a in zip(*xyz)]
        assert eq(dims,bounds(obj),eps=.00001),(node,dims,bounds(obj))
        center=gl([obj[c] for c in 'xyz'])
        for t in range(0,len(positions),3):
            a,b,c=positions[t:t+3]
            normal=norm(cross(diff(b,a),diff(c,a)))
            assert dot(normal,normals[t])>.999 and dot(normal,diff(a,center))>0
            ntri+=1
    return ntri

def save(folder,stem,scene):
    assert scene and re.fullmatch('[a-z0-9_.-]+',stem)
    folder.mkdir(parents=True,exist_ok=True)
    file=folder/(stem+'.glb')
    blob=export(scene)
    count=verify(blob,scene)
    file.write_bytes(blob)
    assert file.read_bytes()==blob
    return dict(file=file.name,triangles=count,objects=len(scene),sha256=hashlib.sha256(blob).hexdigest())
