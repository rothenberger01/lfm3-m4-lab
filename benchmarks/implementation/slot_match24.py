"""Extract repeated positions and determine their assignment from confirmed IDs."""
from measure import decode,T,EOS
from metal_chooser import ConfirmedPrefix
from records_guide import labeled
from itertools import permutations
import re

def parse(prompt,tools):
    if not tools or len(tools)!=1 or tools[0].get("type")!="function":return
    f=tools[0]["function"]
    p=f["parameters"]
    fields=list(p.get("properties",{}))
    if not 2<=len(fields)<=4 or set(fields)!=set(p.get("required",[])):return
    if not all(isinstance(p["properties"][c],dict)and p["properties"][c].get("type")=="string" for c in fields):return
    if not all(isinstance(c,str)and re.fullmatch(r"[\w.-]{1,48}",c)for c in [f["name"],*fields]):return
    text=decode(prompt).rsplit("<|im_start|>user",1)[-1].split("<|im_end|>",1)[0]
    active=labeled(text)
    if all(c.casefold()in active for c in fields):return
    # The labels can be in any language. Keep only repeated, bounded,
    # alphanumeric identifiers. Reject duplicate or incomplete observations.
    tracks=[]
    for name,values in active.items():
        # A label can occur in introductory prose. Trim outside words and
        # decline a broken run if any interior observation is not an ID.
        legal=[j for j,(_,v) in enumerate(values) if re.fullmatch(r"[\w.-]{2,24}",v)
               and any(map(str.isalpha,v))and any(map(str.isdecimal,v))]
        if len(legal)<3:continue
        if legal[-1]-legal[0]+1!=len(legal):return
        values=values[legal[0]:legal[-1]+1]
        if len({v for _,v in values})<2:return
        tracks.append((name,values))
    if len(tracks)!=len(fields) or len({len(t)for _,t in tracks})!=1:return
    tracks.sort(key=lambda col:col[1][0][0])
    # The word of label indices must be a repetition of 0,1,...,d-1.
    stream=sorted((pos,j,val)for j,(_,col)in enumerate(tracks)for pos,val in col)
    size=len(fields)
    if any(i%size!=j for i,(_,j,v)in enumerate(stream)):return
    rows=[tuple(s[2]for s in stream[i:i+size])for i in range(0,len(stream),size)]
    if len(set(rows))!=len(rows)or len(set(rows[0]))!=size:return
    return f["name"],fields,rows

def proposal(name,fields,rows,order):
    out=[]
    for row in rows:
        lines=["<tool_call>",f"<function={name}>"]
        for col,j in zip(fields,order,strict=True):
            lines.extend([f"<parameter={col}>",row[j],"</parameter>"])
        out.append("\n".join(lines+["</function>","</tool_call>"]))
    return T.encode("\n\n".join(out),add_special_tokens=False).ids+[EOS]

class Options:
    def __init__(self,slots,style):
        name,fields,rows=slots
        self.options=[]
        assert style in ("direct","bind")
        # Direct assumes column order and relies on the verifier for correction.
        # Bind waits until the observed suffix singles out a permutation.
        for order in [tuple(range(len(fields)))]if style=="direct"else permutations(range(len(fields))):
            hint=proposal(name,fields,rows,order)
            self.options.append((order,ConfirmedPrefix(hint)))
        self.style=style
    def accept(self,block):
        best=[];length=0
        for order,p in self.options:
            p.accept(block)
            if p.length>length:length=p.length;best=[]
            if p.length==length and length:best.append((order,p))
        if len(best)!=1:return
        order,p=best[0]
        return list(order),p.pattern,length
