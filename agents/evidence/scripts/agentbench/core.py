"""Independent native tool-call episodes. No decoding constraint, answer repair or model judge."""
import copy
import datetime
import hashlib
import json
import math
import re
import threading
import time
from pathlib import Path

HOME = Path(__file__).resolve().parents[2]
DIR = HOME/'data'/'agentbench'

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')

def compact(x):
    return json.dumps(x, ensure_ascii=False, allow_nan=False, separators=(',', ':'))

def digest(x):
    return hashlib.sha256(compact(x).encode()).hexdigest()

def tool(name, description, /, **properties):
    schema = {}
    for k, s in properties.items():
        if isinstance(s, tuple):
            kind, s = s
        else:
            kind = "string"
        schema[k] = {"type":kind}
        if s:
            schema[k]['description'] = s
    return {"type":"function","function":{"name":name, "description":description,
        "parameters":{"type":"object","properties":schema, "required":list(schema),
                      "additionalProperties":False}}}

def num(s=''):
    return ('number',s)
def integer(s=''):
    return ('integer',s)

class Reject(Exception):
    """A bounded, observable tool error, with no hidden test information."""

def require(test, reason):
    if not test:
        raise Reject(reason)

NAME = r"[a-zA-Z_][a-zA-Z0-9_]{0,79}"
CALL = re.compile(r"<tool_call>\s*<function=("+NAME+r")>\s*(.*?)</function>\s*</tool_call>\s*",re.S)
ARG = re.compile(r"<parameter=("+NAME+r")>(.*?)</parameter>\s*",re.S)

def parse(raw):
    """Strict native syntax. Never infer, patch or extract calls from plain prose."""
    body = raw.strip()
    if not any(tag in body for tag in ('<tool_call','</tool_call>', '<function=', '<parameter=')):
        return []
    calls, pos = [], 0
    while pos < len(body):
        m = CALL.match(body, pos)
        require(m is not None, 'malformed_call')
        name, inner = m.groups()
        a, q = {}, 0
        while q < len(inner):
            pm = ARG.match(inner,q)
            require(pm is not None,'malformed_parameters')
            k,v = pm.groups()
            require(k not in a and '<parameter=' not in v and '<tool_call' not in v,'duplicate_or_nested')
            a[k] = v.strip()
            q = pm.end()
        calls.append((name,a))
        pos = m.end()
    return calls

def typed(tools, name, d):
    all_tools = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
    require(name in all_tools, 'unknown tool')
    props = all_tools[name]['properties']
    require(set(d)==set(props), 'required keys: '+','.join(props))
    out = {}
    for k, prop in props.items():
        v = d[k]
        require(len(v)<=1200,'argument too long')
        kind = prop['type']
        if kind == 'number':
            try:
                v = float(v)
            except (ValueError, OverflowError):
                raise Reject(k+' must be a number')
            require(math.isfinite(v) and abs(v)<=1e7,'number out of range')
        elif kind == 'integer':
            require(re.fullmatch(r'[+-]?\d{1,9}',v), k+' must be an integer')
            v = int(v)
        out[k] = v
    return out

class Env:
    """Only schemas, rules (optional), user task and actual tool observations reach the model."""
    family = 'pilot'
    kind = 'unknown'
    level = 1
    system = ''
    max_turns = 6
    max_calls = 8
    max_tokens = 320

    def manifest(self):
        return dict(family=self.family,kind=self.kind,level=self.level,user=self.user,
                    system=self.system,tools=self.tools,initial=self.snapshot(),
                    budget=[self.max_turns,self.max_calls,self.max_tokens])

    def snapshot(self):
        return copy.deepcopy(self.state)

    def grade(self,history,answer):
        raise NotImplementedError

    def system_for(self,mode):
        if mode=='bare':
            return ''
        assert mode=='guide'
        return self.system

    def call(self,name,args):
        raise NotImplementedError

class Task:
    stop = threading.Event()
    def emit(self,*args,**kwargs):
        pass

def invoke(env, name, raw):
    c = dict(name=name, raw=raw, valid=False, ok=False)
    try:
        args = typed(env.tools,name,raw)
        c.update(valid=True,args=args)
        r = env.call(name,args)
        c.update(ok=True,result=copy.deepcopy(r))
    except Reject as e:
        c['result'] = dict(error=str(e))
    return c

def episode(runner, env, mode, key, keep_format=True):
    import inference
    started = now()
    intro = env.system_for(mode)
    messages = ([dict(role='system',content=intro)] if intro else []) + [dict(role='user',content=env.user)]
    task = Task()
    trace = []
    calls = []
    original = env.manifest()
    answer, stop = '', 'steps'
    started_at = time.perf_counter()
    for turn in range(1,env.max_turns+1):
        try:
            tok = inference.encode(runner,messages,env.tools)
        except ValueError as ex:
            if 'токенов' not in str(ex):
                raise
            stop = 'context'
            break
        stats, raw, ids = inference.run_once(runner,task,tok,env.max_tokens,env.tools,turn)
        visible = raw.rsplit('</think>',1)[-1].strip() if '</think>' in raw or '<think>' not in raw else ''
        row = dict(turn=turn, metrics=stats, prompt_sha=inference.digest(tok),output_sha=inference.digest(ids),
                   text=visible, calls=[])
        trace.append(row)
        if stats['finish']!='eos':
            stop = stats['finish']
            break
        try:
            todo = parse(visible)
        except Reject as e:
            row['invalid'] = str(e)
            stop = 'format'
            break
        if not todo:
            answer = visible
            stop = 'answer' if answer else 'empty'
            break
        if len(calls) + len(todo)>env.max_calls:
            stop = 'calls'
            break
        for name, args in todo:
            c = invoke(env,name,args)
            row['calls'].append(c)
            calls.append(c)
        messages.append(dict(role="assistant",content="",tool_calls=[
            dict(type="function",function=dict(name=c['name'],arguments=c.get('args',c['raw'])))
            for c in row['calls']]))
        def observation(value):
            if getattr(env,'plain_strings',False) and isinstance(value,str):
                return value
            return compact(value)
        messages.extend(dict(role='tool',content=observation(c['result'])) for c in row['calls'])
        # Optional terminal tool for a separate intervention. Standard environments
        # have no published attribute and always continue their own dialogue.
        if getattr(env,'published',None) is not None:
            answer = str(env.published)
            stop = 'tool_result'
            break
    wall = (time.perf_counter()-started_at)*1000
    score = env.grade(calls,answer)
    return dict(key=key, mode=mode, start=started, end=now(), ms=round(wall,2), manifest_sha=digest(original),
                family=env.family,kind=env.kind,level=env.level, user=env.user,system=intro,initial=original['initial'],
                final=env.snapshot(),stop=stop,answer=answer,trace=trace,score=score)

def summarize(e):
    return dict(key=e['key'], mode=e['mode'], ok=e['score']['ok'],stop=e['stop'],
                calls=' '.join(c['name']+('' if c['ok'] else '!') for t in e['trace'] for c in t['calls']),
                t=round(e['ms']/1000,2), n=sum(t['metrics']['n'] for t in e['trace']))
