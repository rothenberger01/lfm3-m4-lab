"""Independently rebuild every model input from permitted messages and actual tool responses.
Loads the local tokenizer only. No model weights, database writes or GPU inference.
"""
import sys,hashlib,array,os
from collections import Counter
from report_data import EXPERIMENTS,HERE
from shared import compact,DIR,Path,json

def versions():
    files={p.name:{hashlib.sha256(p.read_bytes()).hexdigest()} for p in HERE.glob('*.py')}
    core=(HERE/'core.py').read_text()
    v2=core[:core.index('        def observation(')]+core[core.index("        messages.extend(dict(role='tool'"):].replace("content=observation(c['result'])","content=compact(c['result'])")
    v1=v2[:v2.index('        # Optional terminal')]+v2[v2.index('    wall = '):]
    for v in (v1,v2):
        files['core.py'].add(hashlib.sha256(v.encode()).hexdigest())
    src=(HERE/'interventions.py').read_text()
    for sep in ['class DraftOnly','class PlainFiles']:
        v=src[:src.index(sep)].rstrip()+'\n'
        files['interventions.py'].add(hashlib.sha256(v.encode()).hexdigest())
    return files
GENERATOR=set('bench core tables shared dialog fileset calendar_lab browser_lab web_driver coding purepy paraphrases interventions second feedback delivery space business customers studio live_sql'.split())

def build(tok,messages,tools):
    serialized=tok.apply_chat_template(messages,tools=tools,tokenize=False,add_generation_prompt=True,
                                         enable_thinking=False,return_dict=False)
    tokens=tok.encode(serialized,add_special_tokens=False)
    return hashlib.sha256(array.array('I',tokens)).hexdigest(),len(tokens)
def from_record(tok,record,plan,label):
    mode=record['mode']
    sysmsg=plan['systems'][mode]
    prompt=plan['manifest']['user']
    assert record['initial']==plan['manifest']['initial']
    assert sysmsg==record['system'] and prompt==record['user']
    messages=([{'role':'system','content':sysmsg}] if sysmsg else [])+[{'role':'user','content':prompt}]
    schema=plan['manifest']['tools']
    plain=plan['manifest'].get('string_observations')=='plain text'
    for step in record['trace']:
        checksum,n=build(tok,messages,schema)
        assert (checksum,n)==(step['prompt_sha'],step['metrics']['prompt_n']),(label,record['key'],mode,step['turn'],checksum,n,step['prompt_sha'],step['metrics']['prompt_n'])
        if step['calls']:
            fns=[]
            for op in step['calls']:
                fn=dict(name=op['name'],arguments=op['args'] if 'args' in op else op['raw'])
                fns.append(dict(type='function',function=fn))
            messages.append(dict(role='assistant',content='',tool_calls=fns))
            for op in step['calls']:
                v=op['result']
                messages.append(dict(role='tool',content=v if plain and isinstance(v,str) else compact(v)))

def audit(final=False):
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['TOKENIZERS_PARALLELISM']='false'
    from transformers import AutoTokenizer
    root=Path(os.environ['TARGET'])
    tok=AutoTokenizer.from_pretrained(str(root),local_files_only=True,trust_remote_code=False)
    source=versions()
    doc={'model':root.name,'tokenizer':{},'series':{},'episodes':0,'prompts':0,'tokens':0}
    for name in ['tokenizer.json','tokenizer_config.json','chat_template.jinja','special_tokens_map.json']:
        doc['tokenizer'][name]=hashlib.sha256((root/name).read_bytes()).hexdigest()
    for l in EXPERIMENTS:
        meta=json.loads((DIR/(l+'.manifest.json')).read_text())
        path=DIR/(l+'.jsonl')
        if not path.exists():
            assert not final,l
            continue
        rs=list(map(json.loads,path.read_text().splitlines()))
        if len(rs)!=meta['n']:
            assert not final,l
            continue
        generation={k:v for k,v in meta['py_sha256'].items() if k.split('.')[0] in GENERATOR}
        assert all(v in source[k] for k,v in generation.items()),l
        plan={e['key']:e for e in meta['episodes']}
        counts=Counter()
        for r in rs:
            from_record(tok,r,plan[r['key']],l)
            counts['episodes']+=1
            counts['prompts']+=len(r['trace'])
            counts['tokens']+=sum(t['metrics']['prompt_n'] for t in r['trace'])
        doc['series'][l]=dict(**counts,plan_sources=generation)
        for k,v in counts.items():doc[k]+=v
        print(l,dict(counts),flush=True)
    print('FULL INPUT REPLAY', {k:doc[k] for k in counts})
    if final:
        assert len(doc['series'])==len(EXPERIMENTS)
        (DIR/'prompt_audit.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':audit('--final' in sys.argv)
