"""A request-local suffix index. Never reads generations from other requests."""
from collections import defaultdict

class Lookup:
    def __init__(self,prompt=(),max_n=12):
        self.ids=[]
        self.last=defaultdict(list)
        self.max_n=max_n
        self.extend(prompt)
    def extend(self,ids):
        for y in ids:
            i=len(self.ids)
            self.ids.append(int(y))
            self.last[y].append(i)
    def propose(self,width,min_match=2):
        if not self.ids or width<1:return [],0
        h=self.ids; n=len(h); longest=0; start=0
        for i in reversed(self.last[h[-1]][-65:-1]):
            lim=min(i+1,self.max_n)
            if lim<=longest:continue
            k=1
            while k<lim and h[i-k]==h[-1-k]:k+=1
            if k>longest:
                longest=k; start=i+1
                if longest==self.max_n:break
        if longest<min_match:return [],longest
        span=h[start:]
        return (span*((width+len(span)-1)//len(span)))[:width],longest

class ToolGrammar:
    """Only markup and function/parameter names declared in this request.

    No example responses, argument values, or server calls are available here.
    Structural continuations are guesses, verified exactly like neural drafts.
    """
    def __init__(self,tools,encode):
        self.encode=encode
        self.edges={}
        self.left=[]
        def edge(a,b):
            key=tuple(encode(a))
            both=encode(a+b)
            if list(key)==both[:len(key)]:self.edges[key]=both[len(key):]
        fns=[t.get("function",t) for t in tools or []]
        if len(fns)==1:
            edge("<tool_call>","\n<function="+fns[0]["name"]+">\n")
        for f in fns:
            params=list(f.get("parameters",{}).get("properties",{}))
            first=("\n<parameter="+params[0]+">\n") if params else "\n</function>\n</tool_call>"
            edge("<function="+f["name"]+">",first)
            edge("<function="+f["name"]+">\n",first[1:])
        for s in ["</function>","</function>\n"]:
            edge(s,"\n</tool_call>" if not s.endswith("\n") else "</tool_call>")
        self.rules=sorted(self.edges.items(),key=lambda k:-len(k[0]))
    def propose(self,h,width):
        for k,v in self.rules:
            if tuple(h[-len(k):])==k:return v[:width]
        return []


def supported_functions(tools):
    """Enable optional grammar hints only for ordinary flat JSON schemas.

    The original tool definitions still go to the tokenizer unchanged.
    A boolean or compound schema needs no special handling in the target.
    Disable the hint for the whole set when any definition is unfamiliar.
    """
    if not isinstance(tools,list) or not tools:return []
    functions=[]
    for item in tools:
        if not isinstance(item,dict):return []
        f=item.get("function",item)
        if not isinstance(f,dict) or not isinstance(f.get("name"),str) or not f["name"]:return []
        spec=f.get("parameters",{})
        if not isinstance(spec,dict):return []
        params=spec.get("properties",{})
        if not isinstance(params,dict):return []
        if any(not isinstance(name,str) or not isinstance(defn,dict) for name,defn in params.items()):
            return []
        functions.append(f)
    return functions


class RequestGuide:
    """Causal structural hints from the current request only.

    At most one local edge of the call schema is expanded. No example calls
    are stored. Values are copied only from a unique literal in this request.
    All guesses, including delimiters and EOS, are subject to the same target.
    """
    def __init__(self,prompt,tools,tokenizer,threshold=14,literals=True):
        import re
        self.prefix=len(prompt)
        self.history=Lookup(prompt,max_n=48)
        self.threshold=threshold
        self.rules=[]
        self.closers={}
        functions=supported_functions(tools)
        if not functions:return
        def enc(text):
            ids=tokenizer.encode(text,add_special_tokens=False)
            return ids.ids if hasattr(ids,"ids") else ids
        self.open=enc("<tool_call>")
        self.start=enc("<parameter=")
        self.end=enc("</parameter>")
        if len(self.open)!=1 or len(self.start)!=1 or len(self.end)!=1:return
        text=tokenizer.decode(prompt,skip_special_tokens=False)
        text=text.rsplit("<|im_start|>user",1)[-1].split("<|im_end|>",1)[0] if literals else ""
        def unique(pat):
            fields=set(re.findall(pat,text))
            return fields.pop() if len(fields)==1 else ""
        date=unique(r"(?<!\d)(\d{4}-\d{2}-\d{2})(?!\d)")
        clock=unique(r"(?<!\d)([012]\d:[0-5]\d)(?!\d)")
        def literal(name,spec):
            field=name.lower()
            if spec.get("format")=="date" or field in ("date","day","start_date"):return date
            if field in ("start","time","start_time","at"):return clock
            if spec.get('type') in ('number','integer'):
                m=re.findall(r"(?<![\d:.-])(\d+(?:\.\d+)?)(?![\d:.-])",text)
                if len(m)==1:return m[0]
            enum=spec.get('enum')
            if isinstance(enum,list):
                found=[str(x) for x in enum if str(x) in text]
                if len(found)==1:return found[0]
            return ""
        # Resolve the next node by the actual generated function and field,
        # including partial function names with common token prefixes.
        for f in functions:
            params=f.get("parameters",{}).get("properties",{})
            names=list(params)
            fn=enc("<tool_call>\n<function="+f["name"]+">\n")
            def header(i):
                if i==len(names):return "</function>\n</tool_call>"
                name=names[i]
                value=literal(name,params[name])
                return "<parameter="+name+">\n"+(value+"\n</parameter>\n" if value else "")
            self.rules.append((fn,fn+enc(header(0))))
            field_rules=[]
            for i,name in enumerate(names):
                k=enc("<parameter="+name+">\n")
                opening=enc(header(i))
                # A partial value never grants permission to issue a call.
                close=enc("\n</parameter>\n"+header(i+1))
                field_rules.append((k,opening,close))
            self.closers[tuple(fn)]=field_rules
    @staticmethod
    def common(candidates):
        if not candidates:return []
        base=candidates[0]
        n=0
        for group in zip(*candidates):
            if len(set(group))!=1:break
            n+=1
        return base[:n]
    def grammar(self):
        if not self.rules:return []
        h=self.history.ids
        locations=self.history.last.get(self.open[0])
        if not locations or locations[-1]<self.prefix:return []
        tail=h[locations[-1]:]
        candidates=[]
        for fn,opening in self.rules:
            if opening[:len(tail)]==tail:candidates.append(opening[len(tail):])
            if tail[:len(fn)]!=fn:continue
            j=self.history.last.get(self.start[0])
            if not j or j[-1]<locations[-1]:continue
            field=h[j[-1]:]
            for key,fragment,closing in self.closers[tuple(fn)]:
                if fragment[:len(field)]==field:candidates.append(fragment[len(field):])
                if field[:len(key)]!=key or len(field)<=len(key):continue
                for nch in range(min(len(closing)-1,len(field)-len(key)),0,-1):
                    if field[-nch:]==closing[:nch]:
                        candidates.append(closing[nch:])
                        break
        return self.common(candidates)
    def propose(self,width):
        if self.rules:
            val=self.grammar()
            if len(val)>=width:return val[:width],"schema"
        # Copy only when a long match gives strong evidence. Reject trivial
        # cyclic padding and matches that span the prompt/answer boundary.
        if self.threshold>0:
            h=self.history.ids
            candidates=[]
            if not h:return [],None
            for j in reversed(self.history.last[h[-1]][-65:-1]):
                if j+1+width>len(h) or j<self.threshold-1:continue
                if j<self.prefix<=j+width or j>=self.prefix and j+1-self.threshold<self.prefix:continue
                if h[j+1-self.threshold:j+1]!=h[-self.threshold:]:continue
                tail=h[j+1:j+1+width]
                if len(set(tail))>=2:candidates.append(tail)
                if len(candidates)==4:break
            if len(self.common(candidates))==width:return candidates[0],"suffix"
        return [],None

