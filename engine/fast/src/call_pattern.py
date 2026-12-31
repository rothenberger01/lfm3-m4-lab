"""Use one completed call in *this* generation as an editable token template.

Nothing here evaluates tools, consults test expectations or emits tokens. At
most one path of the target's tree is offered for exact verification. When
the context is ambiguous, the neural proposer handles the next iteration.
"""
from itertools import permutations
import re


# Flat lists of names, ISO dates, inventory codes and simple numbers.
_ATOM = r"[\w]+(?:[.:/-][\w]+)*"
_SEP = r"(?:\s*[,;]\s*(?:(?:and|or|и|или)\s+)?|\s+(?:and|or|и|или)\s+)"
_LIST = re.compile(rf"(?<![\w-]){_ATOM}(?:{_SEP}{_ATOM})+",re.IGNORECASE)
_SPLIT = re.compile(_SEP,re.IGNORECASE)
_CALL = re.compile(
    r"<tool_call>\s*<function=([^\n<>]+)>(.*?)</function>\s*</tool_call>",re.S)
_FIELD = re.compile(r"<parameter=([^\n<>]+)>\s*([^<>\n]+?)\s*</parameter>")


def lists_from_user(text):
    result=[]
    for group in _LIST.finditer(text):
        items=tuple(_SPLIT.split(group.group(0)))
        if 2<=len(items)<=64 and len(set(items))==len(items):
            result.append(items)
    return result


def advance(fields,axes,order):
    values=list(fields)
    for i in order:
        seq=axes[i]
        if values[i] not in seq:return None
        pos=seq.index(values[i])+1
        values[i]=seq[pos%len(seq)]
        if pos!=len(seq):return tuple(values)
    return None


def next_values(rows,seqs):
    """Infer a nested traversal. Adapt the fast-changing axis to any
    already observed transitions, with no oracle about the expected order.
    """
    axes={}
    for i,s in enumerate(rows[0]):
        candidates=[seq for seq in seqs if s in seq]
        if any(sum(q in seq for q in rows[0])>1 for seq in candidates):return None
        if len(candidates)==1 and candidates[0][0]==s:axes[i]=candidates[0]
    if not 1<=len(axes)<=4 or len(set(axes.values()))!=len(axes):return None
    for order in permutations(reversed(axes)):
        if all(advance(a,axes,order)==b for a,b in zip(rows,rows[1:])):
            return advance(rows[-1],axes,order)
    return None


class CallPattern:
    def __init__(self,tokenizer,tools,prompt,lookahead=False):
        self.decoder=lambda h:tokenizer.decode(h,skip_special_tokens=False)
        def encode(s):
            t=tokenizer.encode(s,add_special_tokens=False)
            return t.ids if hasattr(t,"ids") else t
        self.enc=encode
        from lookup import supported_functions
        self.names={f["name"]:set(f.get("parameters",{}).get("properties",{}))
                    for f in supported_functions(tools)}
        user=self.decoder(prompt).rsplit("<|im_start|>user",1)[-1].split("<|im_end|>",1)[0]
        self.axes=lists_from_user(user)
        self.lookahead=lookahead
        self.prefix=len(prompt)
        self.rows=[]
        self.key=None
        self.closed=-1
        self.sep="\n\n"
        self.guess=[]
        self.opens,self.closes=encode("<tool_call>"),encode("</tool_call>")
        if len(self.opens)!=1 or len(self.closes)!=1:self.axes=[]

    def next_values(self,rows):
        return next_values(rows,self.axes)

    def enabled(self):
        return bool(self.axes)

    def _update(self,h,opened,closed):
        self.guess=[]
        prev=self.closed
        self.closed=closed
        body=self.decoder(h[opened:closed+1])
        match=_CALL.fullmatch(body)
        if not match or match[1] not in self.names:
            self.rows=[]
            return
        fields=list(_FIELD.finditer(body))
        names=tuple(field[1] for field in fields)
        if not fields or len(names)!=len(set(names)) or not set(names)<=self.names[match[1]]:
            self.rows=[]
            return
        if prev>=self.prefix:
            separator=self.decoder(h[prev+1:opened])
            if not separator.strip() and len(separator)<8:self.sep=separator
            else:self.rows=[]
        key=(match[1],names)
        if key!=self.key:self.rows=[]
        self.key=key
        self.rows.append(tuple(f[2] for f in fields))
        if len(self.rows)>64:return
        nxt=self.next_values(self.rows)
        if not nxt or nxt in self.rows:return
        # Change only value spans, keeping the target model's spelling, order
        # and whitespace. Do not create an answer when there is no past call.
        def replace_values(values):
            result=body
            for field,new in zip(reversed(fields),reversed(values)):
                result=result[:field.start(2)]+new+result[field.end(2):]
            return result
        self.guess=self.enc(self.sep+replace_values(nxt))
        following=self.next_values(self.rows+[nxt])
        if following and self.lookahead:
            self.guess+=self.enc(self.sep+replace_values(following))
        elif following:
            self.guess+=self.enc(self.sep+body.split("<parameter=",1)[0])

    def propose(self,history,width):
        if not self.enabled():return []
        h=history.ids
        closes=history.last.get(self.closes[0])
        if not closes or closes[-1]<self.prefix:return []
        pending=[]
        for closed in reversed(closes):
            if closed<=self.closed or closed<self.prefix:break
            pending.append(closed)
            if not self.lookahead:break
        for closed in reversed(pending):
            opened=next((x for x in reversed(history.last.get(self.opens[0],())) if x<closed),-1)
            if opened>=self.prefix:self._update(h,opened,closed)
        if not self.guess:return []
        n=len(h)-self.closed-1
        if n>len(self.guess) or h[self.closed+1:]!=self.guess[:n]:return []
        return self.guess[n:n+width]
