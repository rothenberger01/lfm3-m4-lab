"""One more turn in each of the eight interrupted reservations. The original scores never change.
The actual tools are replayed in a new offline browser. A ninth turn can use the original tools.
"""
from analysis import *
from second import BrowserGuide
from prompt_audit import build
import sys,os
TARGET=DIR/'webcheck.ninth.json'

def rebuild(r):
    env=BrowserGuide('reserve',r['index'])
    messages=[dict(role='system',content=env.system_for(r['mode'])),dict(role='user',content=env.user)]
    assert r['system']==messages[0]['content'] and r['user']==env.user and len(r['trace'])==8
    assert r['initial']==env.snapshot() and r['stop']=='steps'
    history=[]
    for step in r['trace']:
        ops=[]
        assert step['calls'] and step['metrics']['finish']=='eos'
        batch=parse(step['text'])
        assert len(batch)==len(step['calls'])
        for (name,raw),orig in zip(batch,step['calls']):
            op=invoke(env,name,raw)
            assert op==orig
            ops.append(op)
            history.append(op)
        messages.append(dict(role='assistant',content='',tool_calls=[
            dict(type='function',function=dict(name=c['name'],arguments=c.get('args',c['raw']))) for c in ops]))
        messages.extend(dict(role='tool',content=compact(c['result'])) for c in ops)
    assert env.snapshot()==r['final'] and env.grade(history,r['answer'])==r['score']
    return env,messages,history

def result(env,h,text,finish):
    new=[]
    answer=''
    if finish=='eos':
        try:
            batch=parse(text)
            if not batch:answer=text
            elif len(batch)+len(h)<=env.max_calls:
                for name,d in batch:new.append(invoke(env,name,d))
        except Reject:
            pass
    return dict(calls=new,answer=answer,final=env.snapshot(),score=env.grade(h+new,answer))

def run(verify):
    source=subset(load('webcheck'),kind='reserve')
    assert len(source)==8 and len(set(x['key'] for x in source))==8
    if verify:
        from transformers import AutoTokenizer
        tokenizer=AutoTokenizer.from_pretrained(os.environ['TARGET'],local_files_only=True,trust_remote_code=False)
        records=json.loads(TARGET.read_text())
        assert len(records)==8
    else:
        import inference
        assert not TARGET.exists()
        engine=inference.initialize()
        records=[]
    for index,r in enumerate(source):
        env,msg,h=rebuild(r)
        if verify:
            row=records[index]
            assert row['key']==r['key']
            assert build(tokenizer,msg,env.tools)==(row['prompt_sha'],row['metrics']['prompt_n'])
            assert row['verdict']==result(env,h,row['text'],row['metrics']['finish'])
        else:
            tok=inference.encode(engine,msg,env.tools)
            stats,raw,ids=inference.run_once(engine,Task(),tok,env.max_tokens,env.tools,9)
            text=raw.rsplit('</think>',1)[-1].strip() if '</think>' in raw or '<think>' not in raw else ''
            row=dict(key=r['key'],turn=9,at=now(),prompt_sha=inference.digest(tok),output_sha=inference.digest(ids),metrics=stats,text=text,
                 verdict=result(env,h,text,stats['finish']))
            records.append(row)
        print(r['key'],row['verdict']['score']['ok'],row['text'][:145],flush=True)
    if not verify:
        with TARGET.open('x') as f:print(json.dumps(records,ensure_ascii=False,indent=2),file=f)
    print('Extra ninth turns, verify',verify,'correct',sum(v['verdict']['score']['ok'] for v in records),'of',len(records))

if __name__=='__main__':
    run('--verify' in sys.argv)
