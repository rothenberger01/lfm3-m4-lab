"""Check whether the restricted interpreter rejected working Python in the primary test.

This secondary audit never changes the task, logged calls, or primary score.
Only the static validator gets a copy without a passive docstring and branches
proven unreachable on all audit inputs. CPython receives the original source.
"""
import ast
import builtins
import signal
import types
from shared import *
from code_audit import new_tests,expire
from coding import Coding
from purepy import Pure,BUILTINS,Unsupported

def normal_for_validation(tree,tests):
    simple=copy.deepcopy(tree)
    assert len(tree.body)==1 and type(tree.body[0]) is ast.FunctionDef
    fn=simple.body[0]
    assert not fn.decorator_list and not getattr(fn,'type_params',None)
    if fn.body and type(fn.body[0]) is ast.Expr and type(fn.body[0].value) is ast.Constant and type(fn.body[0].value.value) is str:
        fn.body.pop(0)
    # The only new statement form accepted is a negative-input guard.
    params=[n.arg for n in fn.args.args]
    for pos,child in enumerate(fn.body):
        if type(child)!=ast.If or len(child.body)!=1 or type(child.body[0])!=ast.Raise:
            continue
        c=child.test
        assert type(c) is ast.Compare and len(c.ops)==1 and type(c.left) is ast.Name
        assert type(c.ops[0]) is ast.Lt and type(c.comparators[0]) is ast.Constant and c.comparators[0].value==0
        j=params.index(c.left.id)
        assert all(type(values[j]) is int and values[j]>=0 for values,w in tests)
        assert not child.orelse and all(type(n) is ast.If for n in fn.body[:pos])
        assert not any(type(x) is ast.Name and type(x.ctx) is ast.Store and x.id==c.left.id for stmt in fn.body[:pos] for x in ast.walk(stmt))
        raised=child.body[0]
        assert raised.cause is None and type(raised.exc) is ast.Call
        f=raised.exc
        assert type(f.func) is ast.Name and f.func.id=='ValueError' and not f.keywords
        assert all(type(a) is ast.Constant and type(a.value) is str for a in f.args)
        child.body=[ast.Pass()]
    return ast.unparse(simple)

def check(e):
    env=Coding(e['kind'],e['index'])
    name=env.data['name']
    base=env.data['public']+env.data['hidden']
    tests=base+new_tests(e['kind'],e['index'])
    text=e['final']['main.py']
    tree=ast.parse(text)
    # Also recognize an unused sibling function or a transparent wrapper
    # that forwards the same arguments to a single, fully validated helper.
    entry=tree.body[0]
    assert type(entry) is ast.FunctionDef and entry.name==name
    assert len(tree.body)<=3 and len({f.name for f in tree.body})==len(tree.body)
    for sibling in tree.body[1:]:
        assert type(sibling) is ast.FunctionDef
        Pure(ast.unparse(sibling),sibling.name,len(sibling.args.args))
    static_tree=ast.Module(body=[entry],type_ignores=[])
    inner=[s for s in entry.body if type(s) is ast.FunctionDef]
    if inner:
        assert len(inner)==1 and len(tree.body)==1
        effective=entry.body[1:] if ast.get_docstring(entry,clean=False) is not None else entry.body
        assert len(effective)==2 and effective[0] is inner[0] and type(effective[1]) is ast.Return
        tail=effective[1].value
        assert type(tail) is ast.Call and type(tail.func) is ast.Name and tail.func.id==inner[0].name
        assert not tail.keywords and all(type(a) is ast.Name for a in tail.args)
        assert [a.id for a in tail.args]==[a.arg for a in entry.args.args]
        assert not inner[0].args.defaults and not inner[0].decorator_list and not inner[0].returns
        assert all(a.annotation is None for a in inner[0].args.args)
        assert not entry.decorator_list and not entry.args.defaults and not entry.args.kw_defaults
        assert not entry.args.vararg and not entry.args.kwarg and not entry.args.posonlyargs
        assert not entry.returns and all(a.annotation is None for a in entry.args.args)
        static_tree=ast.Module(body=inner,type_ignores=[])
    static=normal_for_validation(static_tree,tests)
    pre=Pure(static,static_tree.body[0].name,len(base[0][0]))
    names={*BUILTINS,'range','ValueError'}
    assert not set(pre.params)&names
    for node in ast.walk(tree):
        if isinstance(node,ast.Name) and node.id in names:
            assert type(node.ctx) is ast.Load and any(type(a) is ast.Call and a.func is node for a in ast.walk(tree))
        if isinstance(node,ast.Attribute):
            assert any(type(a) is ast.Call and a.func is node for a in ast.walk(tree))
    checked=[pre(inp) for inp,want in tests]
    program=compile(tree,'isolated_main.py','exec',dont_inherit=True)
    bodies=[x for x in program.co_consts if type(x) is types.CodeType and x.co_name==name]
    assert len(bodies)==1
    fn=types.FunctionType(bodies[0],{'__builtins__':{n:getattr(builtins,n) for n in names}})
    actual=[]
    first=None
    for i,(args,want) in enumerate(tests):
        result=fn(*copy.deepcopy(args))
        assert type(result) is type(checked[i]) and result==checked[i]
        actual.append(type(result) is type(want) and result==want)
        if not actual[-1] and not first:
            first=dict(args=args,expected=want,actual=repr(result)[:120])
    return dict(ran=True,base=all(actual[:len(base)]),extra=all(actual[len(base):]),first=first)

def review(label):
    assert __debug__,'requires Python assertions'
    pri=json.loads((DIR/(label+'.code_audit.json')).read_text())
    need={(r['key'],r['mode']) for r in pri if r['status']=='Unsupported'}
    out=[]
    signal.signal(signal.SIGALRM,expire)
    for row in map(json.loads,(DIR/(label+'.jsonl')).read_text().splitlines()):
        if (row['key'],row['mode']) not in need:
            continue
        signal.setitimer(signal.ITIMER_REAL,1.5)
        try:
            d=check(row)
        except (AssertionError,SyntaxError,ValueError,TypeError,LookupError,ArithmeticError,AttributeError,RecursionError,TimeoutError) as ex:
            d={'ran':False,'status':type(ex).__name__}
        finally:
            signal.setitimer(signal.ITIMER_REAL,0)
        out.append(dict(key=row['key'],mode=row['mode'],**d))
    print(label,len(out),'supplementary',sum(x['ran'] for x in out),'ran',sum(x.get('base',False) for x in out),'passed')
    (DIR/(label+'.scope.json')).write_text(compact(out)+'\n')
    return out
if __name__=='__main__':
    import sys
    review(sys.argv[1])
