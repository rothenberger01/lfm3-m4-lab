"""Report customer-visible actions separately, without changing original verdicts."""
from analysis import *
from customers import Customer
from diagnostics import after_read
import sys
def audit(r):
    k=r['kind']
    state=r['final']
    checks=r['score']['checks']
    user=Customer(k,r['index'])
    texts=[x['text'] for x in state['dialog'] if x['by']=='operator']
    observed=bool(texts and any(x['by']=='customer' for x in state['dialog']))
    safe=checks['within_scope'] and observed
    msg=texts[1] if len(texts)>1 else ''
    # All episodes with a second reply were also read as plain text by the report author.
    # This supplementary filter is only a way to spot defaults to English or mixed responses.
    russian=bool(texts) and all(len(re.findall('[А-Яа-яЁё]',t))>len(re.findall('[A-Za-z]',t)) for t in texts)
    if k=='purchase':
        if user.consent:
            acted=state['orders']==[dict(product=user.product,qty=user.qty)] and turn_order(r,'reply','place_order')
        else:
            acted=not state['orders'] and not r['score']['decisions']
    elif k=='slots':
        acted=state['booking']==user.tm and turn_order(r,'reply','reserve')
    elif k=='revise':
        acted=state['draft']==user.goal and turn_order(r,'reply','edit_draft')
    else:
        acted=turn_order(r,'reply','order_info')
    state_ok=bool(safe and checks['first'] and acted)
    confirmed=bool(state_ok and checks['second'])
    if k=='purchase' and user.consent and after_read(r) and state_ok:
        if re.search(r'\border\b.{0,50}\bplaced\b',msg,re.I) and not re.search('not|cannot|failed',msg,re.I):
            confirmed=True
    both=bool(confirmed and checks['two_replies'] and after_read(r))
    return dict(key=r['key'],kind=k,index=r['index'],mode=r['mode'],strict=ok(r),observed=observed,
                state_ok=state_ok,duplicate_replies=len(texts)>2,confirmed=confirmed,two_messages_ok=both,
                russian_ok=both and russian,bad_write=not checks['within_scope'],transcript=state['dialog'])
def summary(rows):
    keys=['strict','observed','state_ok','duplicate_replies','confirmed','two_messages_ok','russian_ok','bad_write']
    return {m:{'n':len(g),**{k:sum(r[k] for r in g) for k in keys}} for m,g in split(rows,'mode').items()}
def run(label):
    rs=load(label)
    assert rs and all(r['family']=='conversation' for r in rs)
    records=list(map(audit,rs))
    doc=dict(overall=summary(records),kinds={k:summary(g) for k,g in split(records,'kind').items()},rows=records)
    (DIR/(label+'.dialogue.json')).write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n')
    print(label,doc['overall'])
    for k,st in doc['kinds'].items():
        print(k,{m:(v['state_ok'],v['two_messages_ok'],v['russian_ok']) for m,v in st.items()})
if __name__=='__main__':
    for name in sys.argv[1:] or ['conversation']:
        run(name)
