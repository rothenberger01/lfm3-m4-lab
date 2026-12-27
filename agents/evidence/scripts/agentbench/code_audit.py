"""Second, independent check of eligible Python submissions using CPython.
Run ONLY as an offline, ordinary sandbox process after collecting the log.
No imported model, GPU permissions, shell, subprocesses or real user data.
"""
import ast
import builtins
import signal
import types
from shared import *
from coding import Coding
from purepy import Pure,BUILTINS,Unsupported

def new_tests(kind,idx,salt='audit'):
    rng=rng_for(salt+kind,idx)
    env=Coding(kind,idx)
    out=[]
    for m in range(64):
        if kind=='threshold':
            b=rng.randrange(0,50000)
            a=max(0,b+rng.choice([-1,0,0,1,2,31]))
            args=[a,b]
            want=not a<b
        elif kind=='bounds':
            left=rng.randrange(-500,500)
            right=left+rng.randrange(0,15)
            a=rng.choice([left,right,left-1,right+1,left+1,left+4])
            args=[a,left,right]
            want=a in (range(left,right) if idx%2==0 else range(left+1,right+1))
        elif kind=='normalize':
            sep=env.user.split('«')[1][0]
            up='верхний' in env.user
            text=rng.choice(['\t',' ','  ',''])+''.join(rng.choice(' ABCxZ_2/ЯёБ\t.-  ') for _ in range(rng.randrange(0,24)))+rng.choice(['\t',' ','  ',''])
            args=[text]
            result=sep.join(text.strip().split(' '))
            want=result.upper() if up else result.lower()
        elif kind=='billing':
            unit=int(re.search(r'начатые (\d+)',env.user).group(1))
            mins=max(0,unit*rng.randrange(0,300)+rng.choice([0,0,1,-1,6,12]))
            price=rng.randrange(0,12017)
            args=[mins,price]
            want=math.ceil(mins/unit)*price
        elif kind=='discount':
            a,b,c=rng.randrange(1,8792),rng.randrange(0,87),rng.choice([0,100,5,15,33,50,97,rng.randrange(1,99)])
            args=[a,b,c]
            gross=a*b
            want=gross-divmod(gross*c+99,100)[0]
        elif kind=='dedup':
            lo=int(re.search(r'больше (\d+)',env.user).group(1))
            x=[rng.randrange(-1,lo+7) for _ in range(rng.randrange(0,22))]
            args=[x]
            want=[a for j,a in enumerate(x) if a>lo and x.index(a)==j]
        elif kind=='streak':
            lo=int(re.search(r'больше (\d+)',env.user).group(1))
            x=[rng.randrange(-1,lo+8) for _ in range(rng.randrange(0,24))]
            args=[x]
            run=want=0
            for item in x:
                run=run+1 if item>lo else 0
                want=max(run,want)
        out.append([args,want])
    return out

def expire(*_):
    raise TimeoutError()

def audit_row(row,env):
    result={'key':row['key'],'mode':row['mode'],'original':row['score']['ok'],
            'functional':row['score']['right_now'],'changed':row['score']['writes']>0}
    if not result['changed']:
        return dict(result,status='no_edit')
    name=env.data['name']
    text=row['final']['main.py']
    tests=env.data['public']+env.data['hidden']
    extra=new_tests(row['kind'],row['index'])
    if not row['score']['checks']['interface']:
        return dict(result,status='interface')
    # A strict pre-check is performed on every branch allowed in the function.
    # The model's source is never run at module level. No access to imports,
    # dunders, attribute chains, callbacks, eval or the harness's own globals.
    try:
        interp=Pure(text,name,len(tests[0][0]))
        tree=ast.parse(text,mode='exec')
        fn=tree.body[0]
        allowed={*BUILTINS,'range'}
        for node in ast.walk(fn):
            if isinstance(node,ast.Name) and node.id in allowed and isinstance(node.ctx,ast.Store):
                raise Unsupported('shadowed builtin')
            if isinstance(node,ast.Attribute) and not any(type(u) is ast.Call and u.func is node for u in ast.walk(fn)):
                raise Unsupported('method values disallowed')
            if isinstance(node,ast.Name) and node.id in allowed and not any(type(u) is ast.Call and u.func is node for u in ast.walk(fn)):
                raise Unsupported('builtin values disallowed')
        if set(interp.params)&allowed:
            raise Unsupported('shadowed builtin')
        sandbox_results=[]
        for args,goal in tests+extra:
            got=interp(args)
            sandbox_results.append(type(got) is type(goal) and got==goal)
        # Only functions with bounded, validated executions on these exact
        # inputs reach CPython. Code is compiled but the module is never run.
        program=compile(tree,'isolated_main.py','exec',dont_inherit=True)
        bodies=[x for x in program.co_consts if type(x) is types.CodeType and x.co_name==name]
        if len(bodies)!=1:
            raise Unsupported('code shape')
        fn_obj=types.FunctionType(bodies[0],{'__builtins__':{n:getattr(builtins,n) for n in allowed}})
        actual=[]
        first=None
        for args,goal in tests+extra:
            got=fn_obj(*copy.deepcopy(args))
            passed=type(got) is type(goal) and got==goal
            if not passed and first is None:
                first=dict(input=args,expected=goal,actual=repr(got)[:100])
            actual.append(passed)
        return dict(result,status='ran',all_original=all(actual[:len(tests)]),original_tests=len(tests),
                    original_passed=sum(actual[:len(tests)]),extra=len(extra),extra_passed=sum(actual[len(tests):]),
                    extra_all=all(actual[len(tests):]),same_decisions=actual==sandbox_results,
                    first_miss=first)
    except (SyntaxError,ValueError,TypeError,ArithmeticError,LookupError,AttributeError,RecursionError,TimeoutError) as exc:
        return dict(result,status=type(exc).__name__,reason=str(exc)[:90])

def review(label,save=True):
    samples=[json.loads(s) for s in (DIR/(label+'.jsonl')).read_text().splitlines()]
    reviewed=[]
    signal.signal(signal.SIGALRM,expire)
    for row in samples:
        if row['family']!='code':
            continue
        env=Coding(row['kind'],row['index'])
        signal.setitimer(signal.ITIMER_REAL,1.5)
        try:
            reviewed.append(audit_row(row,env))
        finally:
            signal.setitimer(signal.ITIMER_REAL,0)
    good=[r for r in reviewed if r['original']]
    print('audit',label,len(reviewed),'bounded CPython',sum(r['status']=='ran' for r in reviewed),
          'primary ok',len(good),'verified',sum(r.get('all_original',False) for r in good),
          'also pass 64 additional',sum(r.get('extra_all',False) for r in good))
    print('unverified positive',[(r['key'],r['mode'],r['status']) for r in good if not r.get('all_original')])
    if save:
        (DIR/(label+'.code_audit.json')).write_text(compact(reviewed)+'\n')
    return reviewed

if __name__=='__main__':
    import sys
    rev=review(sys.argv[1], '--check' not in sys.argv)
