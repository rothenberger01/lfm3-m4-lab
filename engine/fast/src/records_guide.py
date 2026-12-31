"""Infer a value substitution from the current request and confirmed calls.

True fields come only from a completed call in this stream. Values proposed
for later rows come from a table, repeated prose labels or matched user
lists. Prefixes, predicted offsets and field values always go to the target.
"""
from __future__ import annotations
from call_pattern import CallPattern,next_values
import json,re

# Limit all inferred fields to small, literal spans. Never evaluate text.
LABEL=re.compile(r'''(?<![\w-])([\w-]{2,48})(?:["']?[ \t]*[:=][ \t]*|[ \t]+)(?=["'«\w])''')
ARG=re.compile(r'''(?:["«']([^"»'\n<>]{1,96})["»']|([\w]+(?:[.:/-]\w+)*))''')
QUOTED=re.compile(r'''["«']([^"»'\n<>]{1,96})["»']''')
NUMBERS=re.compile(r"^[\d\s.:/+-]+$")
COMMON={"by","в","из","по","со","и","or","and","for","to","of","the","at","on","и","на","in","as"}


def safe(value):
    if type(value) not in (int,str,float):return ""
    s=str(value).strip()
    return s if len(s)<=96 and s and not set("<>\n\r\t")&set(s) else ""


def records_from_text(text):
    """Produce at most 32 rectangular tables, each with <=64 rows."""
    decoder=json.JSONDecoder()
    out=[]
    for i,match in enumerate(re.finditer(r'\[\s*\{',text)):
        if i==32:break
        try:
            table,_=decoder.raw_decode(text,match.start())
        except (ValueError,RecursionError):continue
        if not isinstance(table,list) or not 2<=len(table)<=64:continue
        if not all(isinstance(row,dict) and len(row)<=32 for row in table):continue
        keys=list(table[0])
        if not keys or not all(set(row)==set(keys) for row in table):continue
        out.append((tuple(keys),[tuple(safe(row[k]) for k in keys) for row in table]))
    for sep in ('|','\t',';',','):
        rows=[]
        for line in text.splitlines()+[""]:
            parts=tuple(safe(x.strip(" \t\"'«»")) for x in line.strip().strip("|").split(sep))
            if len(parts)>=2 and all(re.fullmatch(r"[: ]*-{2,}[: ]*",p) for p in parts):continue
            if rows and len(rows[0])!=len(parts):
                if 2<=len(rows)<=65:out.append(((),rows))
                rows=[]
            if 2<=len(parts)<=32:rows.append(parts)
            if len(out)>=32:return out[:32]
    return out[:32]


def labeled(text):
    """Extract repeated local labels such as 'sector X ... sector Y'."""
    vals={}
    for hit in LABEL.finditer(text):
        key=hit[1].casefold()
        if key in COMMON or NUMBERS.fullmatch(key):continue
        m=ARG.match(text,hit.end())
        if not m:continue
        val=safe(m[1] or m[2])
        if val:vals.setdefault(key,[]).append((hit.start(),val))
    return {k:v for k,v in vals.items() if 2<=len(v)<=64}


def aligned(first,fields,table):
    """Return a substitution table only if every slot is unambiguous."""
    headings,rows=table
    if not rows or len(first)>32:return None
    start=0
    if not headings and len(rows)>2 and set(fields)&set(rows[0]):
        headings=rows[0]
        start=1
    if len(rows)-start<2:return None
    indices=[]
    for key,value in zip(fields,first,strict=True):
        if headings and headings.count(key)==1:
            j=headings.index(key)
            if rows[start][j]!=value:return None
        else:
            choices=[i for i,x in enumerate(rows[start]) if value==x]
            if len(choices)!=1:return None
            j=choices[0]
        if j in indices:return None
        indices.append(j)
    result=[tuple(row[j] for j in indices) for row in rows[start:]]
    if len(set(result))!=len(result) or not all(all(r) for r in result):return None
    return result


def zipped_labels(first,fields,labels):
    candidates=[]
    for value,name in zip(first,fields,strict=True):
        possible=[v for k,v in labels.items() if v[0][1]==value]
        explicit=labels.get(name.casefold())
        if explicit and explicit[0][1]==value:possible=[explicit]
        if len(possible)>1:return None
        candidates.append(possible[0] if possible else None)
    movable=[v for v in candidates if v]
    # At least two different varying fields provide evidence of paired rows.
    if len(movable)<2 or any(len(c)!=len(movable[0]) for c in movable):return None
    for r in range(1,len(movable[0])):
        if max(c[r-1][0] for c in movable)>=min(c[r][0] for c in movable):return None
    data=[tuple(col[r][1] if col else value for value,col in zip(first,candidates))
          for r in range(len(movable[0]))]
    return data if len(set(data))==len(data) else None


def quoted_sequences(user):
    items=[]
    for group in re.finditer(r'''(?:["«'][^"»'\n<>]{1,96}["»'](?:\s*(?:[,;]|и\b|and\b)\s*)?){2,64}''',user,re.I):
        values=tuple(QUOTED.findall(group[0]))
        if len(values)==len(set(values)) and len(values)>=2:items.append(values)
    return items


class RecordPattern(CallPattern):
    def __init__(self,tokenizer,tools,prompt):
        super().__init__(tokenizer,tools,prompt,lookahead=True)
        user=self.decoder(prompt).rsplit("<|im_start|>user",1)[-1].split("<|im_end|>",1)[0]
        self.axes.extend(quoted_sequences(user))
        self.tables=records_from_text(user)
        self.labels=labeled(user)
        self.memo={}

    def enabled(self):
        return bool(self.names and len(self.opens)==len(self.closes)==1 and
                    (self.axes or self.tables or self.labels))

    def next_values(self,rows):
        fields=self.key[1]
        key=(fields,rows[0])
        if key not in self.memo:
            tracks=[aligned(rows[0],fields,x) for x in self.tables]
            tracks.append(zipped_labels(rows[0],fields,self.labels))
            self.memo[key]=[x for x in tracks if x is not None]
        matched=[x for x in self.memo[key] if x[:len(rows)]==rows]
        if matched:
            choices={x[len(rows)] if len(rows)<len(x) else None for x in matched}
            return choices.pop() if len(choices)==1 else None
        return next_values(rows,self.axes)

    def propose(self,history,width):
        guess=super().propose(history,width)
        if 0<len(guess)<7 and guess[-1:]==self.closes:
            # Give a partially covered final call the same M8 target check.
            # EOS padding only proposes the end. It cannot terminate a stream.
            return guess+[124900]*(7-len(guess))
        return guess
