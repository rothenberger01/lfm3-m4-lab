"""Small bounded interpreter for submitted Python functions.

No eval/exec, imports, filesystem, interpreter objects, or user callbacks. Runs only
the pure fragment below. A separate judge supplies test inputs as ordinary data.
"""
import ast
import copy
import math
import operator
import re

class Unsupported(ValueError):
    pass

def ok(condition,msg='unsupported operation'):
    if not condition:
        raise Unsupported(msg)

def bounded(v):
    if type(v) is str:
        ok(len(v)<=256,'string too long')
    elif type(v) is int:
        ok(abs(v)<10**15,'integer too large')
    elif type(v) is float:
        ok(math.isfinite(v) and abs(v)<10**15,'invalid float')
    elif type(v) in (list,tuple,set,dict):
        ok(len(v)<=96,'collection too large')
        for x in v:
            ok(type(x) in (int,float,str,bool,type(None)),'nested collection')
            if type(v) is dict:
                ok(type(v[x]) in (int,float,str,bool,type(None)),'nested mapping')
    elif v is not None and type(v) is not bool:
        raise Unsupported('invalid type')
    return v

def var(s):
    ok(re.fullmatch('[A-Za-z][a-zA-Z_0-9]{0,35}',s),'invalid variable')
    return s

def no_type_hacks(n):
    if n is None:
        return
    # Annotations are treated as data only, never executed.
    if type(n) is ast.Name:
        ok(n.id in ('int','str','float','bool','list','List'),'unsupported type hint')
    elif type(n) is ast.Subscript:
        no_type_hacks(n.value)
        no_type_hacks(n.slice)
    else:
        raise Unsupported('unsupported type hint')

ARITH={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.FloorDiv:operator.floordiv,
       ast.Div:operator.truediv,ast.Mod:operator.mod}
CHECK={ast.Lt:operator.lt,ast.LtE:operator.le,ast.Gt:operator.gt,ast.GtE:operator.ge,
       ast.NotEq:operator.ne,ast.Eq:operator.eq,ast.In:lambda a,b:a in b,ast.NotIn:lambda a,b:a not in b,
       ast.Is:operator.is_,ast.IsNot:operator.is_not}
BUILTINS=dict(abs=abs,int=int,float=float,str=str,bool=bool,len=len,round=round,min=min,max=max,
              sum=sum,sorted=sorted,list=list,set=set,all=all,any=any)
METHODS={str:('strip','lstrip','rstrip','lower','upper','replace','startswith','endswith','casefold','split','join','isdigit'),
         list:('append','count','index'), set:('add',),dict:('get','keys','values')}
TYPES=(ast.FunctionDef,ast.arguments,ast.arg,ast.Return,ast.If,ast.IfExp,ast.Expr,ast.Assign,ast.AugAssign,
       ast.For,ast.Continue,ast.Break,ast.Pass,ast.Name,ast.Attribute,ast.Constant,ast.BinOp,ast.UnaryOp,
       ast.BoolOp,ast.Compare,ast.Call,ast.Load,ast.Store,ast.List,ast.Set,ast.Tuple,ast.Dict,
       ast.ListComp,ast.SetComp,ast.GeneratorExp,ast.comprehension,ast.Subscript,ast.Slice,ast.And,ast.Or,
       ast.Not,ast.USub,ast.UAdd)+tuple(ARITH)+tuple(CHECK)

class Flow(Exception):
    def __init__(self,k,v=None):
        self.k,self.v=k,v

class Pure:
    def __init__(self,text,name,argc):
        ok(len(text)<=1300,'source too long')
        parsed=ast.parse(text)
        ok(len(parsed.body)==1 and type(parsed.body[0]) is ast.FunctionDef,'expected one complete def')
        fn=parsed.body[0]
        ok(fn.name==name,'function name must be '+name)
        ok(not fn.decorator_list and not getattr(fn,'type_params',None),'decorators or type parameters')
        ar=fn.args
        ok(len(ar.args)==argc and not(ar.defaults or ar.posonlyargs or ar.kwonlyargs or ar.kwarg or ar.vararg),'signature changed')
        self.params=[var(a.arg) for a in ar.args]
        ok(len(set(self.params))==argc,'duplicate argument')
        for a in ar.args:
            no_type_hacks(a.annotation)
        no_type_hacks(fn.returns)
        self.body=fn.body
        nodes=list(ast.walk(fn))
        ok(len(nodes)<=190,'source too complex')
        for n in nodes:
            ok(type(n) in TYPES,'unsupported Python: '+type(n).__name__)
            ok(type(n) is not ast.FunctionDef or n is fn,'nested definition')
            if type(n) is ast.Call:
                ok(type(n.func) in (ast.Attribute,ast.Name) and not n.keywords,'simple calls only')
                if type(n.func) is ast.Name:
                    ok(n.func.id in BUILTINS or n.func.id=='range','unsupported function '+n.func.id)
            if type(n) is ast.Attribute:
                ok(n.attr in sum(METHODS.values(),()),'unsupported attribute '+n.attr)
            if type(n) is ast.Name:
                var(n.id)
            if type(n) is ast.Constant:
                bounded(n.value)
            if type(n) is ast.comprehension:
                ok(not n.is_async,'async')
    def tick(self):
        self.steps-=1
        ok(self.steps>=0,'step limit')
    def binary(self,op,a,b):
        if type(op) is ast.Mult:
            if type(a) in (str,list,tuple):
                ok(type(b) is int and abs(b)<=96,'repeat bound')
            if type(b) in (str,list,tuple):
                ok(type(a) is int and abs(a)<=96,'repeat bound')
        if type(op) is ast.Mod:
            ok(type(a) in (int,float),'numeric remainder only')
        return bounded(ARITH[type(op)](a,b))
    def expr(self,n):
        if n is None:
            return None
        self.tick()
        t=type(n)
        v=self.expr
        if t is ast.Name:
            ok(n.id in self.frame,'undefined variable '+n.id)
            return self.frame[n.id]
        if t is ast.Constant:
            return n.value
        if t is ast.IfExp:
            return v(n.body if v(n.test) else n.orelse)
        if t is ast.BinOp:
            return self.binary(n.op,v(n.left),v(n.right))
        if t is ast.UnaryOp:
            return bounded({ast.USub:operator.neg,ast.UAdd:operator.pos,ast.Not:operator.not_}[type(n.op)](v(n.operand)))
        if t is ast.BoolOp:
            for child in n.values:
                value=v(child)
                if bool(value)==(type(n.op) is ast.Or):
                    break
            return value
        if t is ast.Compare:
            a=v(n.left)
            for op,other in zip(n.ops,n.comparators):
                b=v(other)
                if not CHECK[type(op)](a,b):
                    return False
                a=b
            return True
        if t in (ast.List,ast.Tuple,ast.Set):
            return bounded({ast.List:list,ast.Tuple:tuple,ast.Set:set}[t](v(x) for x in n.elts))
        if t is ast.Dict:
            return bounded({v(k):v(z) for k,z in zip(n.keys,n.values)})
        if t in (ast.ListComp,ast.GeneratorExp,ast.SetComp):
            ok(len(n.generators)==1 and type(n.generators[0].target) is ast.Name,'one comprehension loop only')
            gen=n.generators[0]
            prior=self.frame
            self.frame=prior.copy()
            result=[]
            for x in v(gen.iter):
                self.tick()
                self.frame[gen.target.id]=x
                if all(v(c) for c in gen.ifs):
                    result.append(v(n.elt))
            self.frame=prior
            return bounded(set(result) if t is ast.SetComp else result)
        if t is ast.Subscript:
            src=v(n.value)
            sub=n.slice
            ind=slice(v(sub.lower),v(sub.upper),v(sub.step)) if type(sub) is ast.Slice else v(sub)
            return bounded(src[ind])
        if t is ast.Call:
            args=[v(a) for a in n.args]
            if type(n.func) is ast.Name:
                name=n.func.id
                ok(name not in self.frame,'builtin overwritten')
                if name=='range':
                    r=range(*args)
                    ok(len(r)<=96,'range too long')
                    return list(r)
                if name=='round' and len(args)>1:
                    ok(type(args[1]) is int and abs(args[1])<=12,'round precision')
                return bounded(BUILTINS[name](*args))
            obj=v(n.func.value)
            attr=n.func.attr
            ok(attr in METHODS.get(type(obj),()),'method not supported')
            if attr in ('append','add'):
                ok(len(args)==1 and type(args[0]) in (int,float,str,bool,type(None)),'scalar only')
            new=getattr(obj,attr)(*args)
            bounded(obj)
            if attr in ('keys','values'):
                new=list(new)
            return bounded(new)
        raise Unsupported('unsupported expression '+t.__name__)
    def block(self,nodes):
        for n in nodes:
            self.tick()
            t=type(n)
            if t is ast.Return:
                raise Flow('return',self.expr(n.value))
            elif t is ast.If:
                self.block(n.body if self.expr(n.test) else n.orelse)
            elif t is ast.For:
                ok(type(n.target) is ast.Name and not n.orelse,'simple for only')
                for x in self.expr(n.iter):
                    self.tick()
                    self.frame[n.target.id]=x
                    try:
                        self.block(n.body)
                    except Flow as ex:
                        if ex.k=='break':
                            break
                        if ex.k=='continue':
                            continue
                        raise
            elif t in (ast.Continue,ast.Break):
                raise Flow('continue' if t is ast.Continue else 'break')
            elif t is ast.Assign:
                ok(len(n.targets)==1 and type(n.targets[0]) is ast.Name,'assign a variable only')
                self.frame[n.targets[0].id]=self.expr(n.value)
            elif t is ast.AugAssign:
                ok(type(n.target) is ast.Name,'assign a variable only')
                self.frame[n.target.id]=self.binary(n.op,self.expr(n.target),self.expr(n.value))
            elif t is ast.Expr:
                self.expr(n.value)
            elif t is ast.Pass:
                pass
            else:
                raise Unsupported('unsupported statement')
    def __call__(self,inputs):
        self.frame=dict(zip(self.params,copy.deepcopy(inputs)))
        self.steps=1800
        try:
            self.block(self.body)
        except Flow as ex:
            ok(ex.k=='return','break or continue outside loop')
            return bounded(ex.v)
        return None

def evaluate(code,name,tests):
    """Return bounded diagnostics. Caller controls which tests are visible."""
    try:
        module=Pure(code,name,len(tests[0][0]))
    except (SyntaxError,ValueError,TypeError,OverflowError,RecursionError) as ex:
        return dict(passed=0,total=len(tests),error=str(ex)[:140],issue=type(ex).__name__)
    passed=0
    first=None
    for inp,want in tests:
        try:
            got=module(inp)
            if type(got)==type(want) and got==want:
                passed+=1
                continue
            show=got if type(got) in (bool,int,float,str,list,type(None)) else repr(got)[:130]
        except (ValueError,TypeError,LookupError,ArithmeticError,RecursionError,AttributeError) as ex:
            show=type(ex).__name__+': '+str(ex)[:130]
        if first is None:
            first=dict(input=inp,expected=want,actual=show)
    ret=dict(passed=passed,total=len(tests))
    if first is not None:
        ret['first_failure']=first
    return ret
