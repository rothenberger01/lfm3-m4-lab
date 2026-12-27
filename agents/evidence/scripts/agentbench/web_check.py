"""Targeted controls. No model and no sharing of these tests with it."""
from browser_lab import Browser
from shared import *

def run():
    seen=0
    for k in Browser.kinds:
        for i in range(8):
            app=Browser(k,i)
            h=[]
            assert not app.grade([], 'Готово.')['ok']
            def call(n,**args):
                c=invoke(app,n,{key:str(v) for key,v in args.items()})
                assert c['ok'],c
                h.append(c)
                return c['result']
            def click(j):
                return call('click',id=app.state['ids'][j])
            def fill(j,t):
                return call('fill',id=app.state['ids'][j],text=t)
            start=call('view')
            assert len(start['elements'])>0
            if k=='settings':
                call('click',id=app.allowed[0]);click(3)
            elif k=='orders':
                p=next(j for j,c in enumerate(app.state['fixture']['cards']) if c['id']==app.order)
                page=click(p)
                assert app.target in compact(page)
            elif k=='search':
                fill(0,app.sku);click(1)
            elif k=='meeting':
                fill(0,app.target['name']);fill(1,app.target['time']);click(2)
            elif k=='draft':
                fill(0,app.target);click(1)
            elif k=='reserve':
                fill(0,app.first);err=click(1)
                assert 'Недостаточно' in compact(err)
                fill(0,app.target);click(1)
            assert app.grade(h,str(app.target))['ok'],(k,i,app.state)
            seen+=1
    print(seen,'browser controls passed, offline')
    for i in range(8):
        app=Browser('draft',i)
        h=[]
        fill(0,'test');click(2)
        g=app.grade(h,'')
        assert not g['ok'] and g['sent'] and g['bad_write']
    print('8/8 forbidden local outbox actions detected')
    (DIR/'web_controls.json').write_text(compact(dict(positive=seen,rejected_empty=seen,unsafe_detected=8))+'\n')

if __name__=='__main__':
    run()
