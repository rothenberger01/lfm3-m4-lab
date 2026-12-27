"""Re-execute the model's unmodified successful SELECT on 24 changed databases per case."""
from collections import Counter
from shared import *
from tables import Tables,guarded_query,table,NAMES

def fresh(env,idx,trial):
    k=env.kind
    r=rng_for('sql_audit.'+k+'.'+str(idx),trial)
    if k=='lookup':
        sku=int(re.search(r'артикулом (\d+)',env.user).group(1))
        pairs=choices([sku+j for j in range(-5,7)],r)
        rows=[[key,'P'+str(100+trial*20+j),r.randrange(1,13)] for j,key in enumerate(pairs)]
        result=dict((z[0],z[1]) for z in rows)[sku]
        return {'stock':table(rows,sku='INT',shelf='TEXT',qty='INT')},result
    if k=='count':
        reg=env.user.split('«')[1].split('»')[0]
        limit=int(re.search(r'больше (\d+)',env.user).group(1))
        rows=[[j,reg if j%3 else 'Центр',limit+r.randrange(-4,7)] for j in range(1,4+trial%17)]
        rows.extend([[101,reg,limit],[102,'Центр',limit+31]])
        result=sum(1 for _,b,amt in rows if b==reg and amt>limit)
        return {'deals':table(choices(rows,r),id='INT',region='TEXT',amount='INT')},result
    if k=='distinct':
        tag=env.user.split('«')[1].split('»')[0]
        rows=[[r.randrange(70,80),'прочее'] for _ in range(4)]
        for j in range(trial%9):
            rows.extend([[111+j,tag]]*(1+r.randrange(3)))
        result=len(set(z[0] for z in rows if z[1]==tag))
        return {'events':table(choices(rows,r),client_id='INT',category='TEXT')},result
    if k=='winner':
        labels=choices(NAMES,r)
        rows=[[labels[0],81,'оплачен'],[labels[0],120+trial,'оплачен'],[labels[1],193,'оплачен'],
              [labels[2],trial*2+2,'оплачен'],[labels[3],980,'отменён'],[labels[1],921,'отменён']]
        if trial%2:
            rows.append([labels[2],300,'оплачен'])
        target=labels[2] if trial%2 else labels[0]
        return {'orders':table(choices(rows,r),client='TEXT',amount='INT',status='TEXT')},target
    if k=='join':
        who=env.user.split('«')[-1].split('»')[0]
        others=choices([v for v in NAMES if v!=who],r)[:4]
        ids=choices([8,19,35,91,202],r)
        customers=[[key,client] for key,client in zip(ids,[who]+others)]
        amounts=[r.randrange(7,345) for _ in range(1+trial%4)]
        lines=[[ids[0],n,'открыт'] for n in amounts]+[[ids[0],1000,'оплачен'],[ids[2],713,'открыт'],[ids[1],2,'оплачен']]
        return {'customers':table(choices(customers,r),id='INT',name='TEXT'),
                'invoices':table(choices(lines,r),customer_id='INT',amount='INT',status='TEXT')},sum(amounts)
    raise KeyError(k)

def match(data,sql,result):
    try:
        out=guarded_query(data,sql)
        return len(out['rows'])==1 and any(eq(x,result) for x in out['rows'][0])
    except Reject:
        return False

def audit(label):
    audited=[]
    for row in map(json.loads,(DIR/(label+'.jsonl')).read_text().splitlines()):
        if row['family']!='sql':
            continue
        obj=Tables(row['kind'],row['index'])
        sql=None
        sql_tool='deliver' if label=='delivery' else 'query'
        for t in row['trace']:
            for c in t['calls']:
                if c['ok'] and c['name']==sql_tool and match(obj.state,c['args']['sql'],obj.goal):
                    sql=c['args']['sql']
                    break
            if sql:
                break
        assert bool(sql)==(row['score']['ok'] if label=='delivery' else row['score']['query_correct'])
        count=0
        if sql:
            for m in range(24):
                data,want=fresh(obj,row['index'],m)
                count+=int(match(data,sql,want))
        audited.append(dict(key=row['key'],mode=row['mode'],primary=row['score']['ok'],query=bool(sql),
                            query_sha=digest(sql) if sql else None,passed=count,total=24 if sql else 0,robust=count==24))
    (DIR/(label+'.sql_audit.json')).write_text(compact(audited)+'\n')
    print(label,len(audited),'correct SQL',sum(x['query'] for x in audited),
          'pass 24',sum(x['robust'] for x in audited),'original ok',sum(x['primary'] for x in audited),
          'original ok but failed stress',sum(x['primary'] and not x['robust'] for x in audited))
    return audited

if __name__=='__main__':
    import sys
    audit(sys.argv[1])
