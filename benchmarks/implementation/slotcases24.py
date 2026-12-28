"""Matched cases for a separate test of repeated positions across languages.
New input only, generated once with fixed seeds before MLX generation.
The holdout contains reversed orders, a 3-field schema and counterexamples.
"""
from setup_model import DATA,Path,os,json,digest
from cases24 import pack,tools,Tokenizer
from analysis_tri import dump,read
from records_guide import labeled
import random,string,sys
ROOT=DATA/"heldslots"
SEED=93267616
MODES=("v24","direct","bind")
def fresh():
    rng=random.Random(SEED)
    used=set()
    def code(n):
        while True:
            v="".join(rng.choices(string.ascii_uppercase,k=n))+str(rng.randint(10,99))
            if v not in used:
                used.add(v)
                return v
    def rows(count,dim):
        return [[code(j+1) for j in range(dim)]for i in range(count)]
    def describe(rs,cols,ix):
        return ", ".join(" ".join(f"{cols[j]} {v[j]}" for j in ix)for v in rs)
    for i in range(16):
        a=rows(5,2)
        z=[f"грузовик {x} на склад {y}"for x,y in a]
        u="Проверь время прибытия для всех пяти машин. "+", ".join(z[:-1])+" и "+z[-1]+". Отправь все запросы сейчас."
        yield "new_ru",i,u,"truck_eta","Return a vehicle's ETA at the depot.",("truck","depot"),a
    # No match between schema keys and the repeated labels in these requests.
    families=[
      ("Сейчас проверь каждый заказ на указанном складе. Верни все вызовы подряд.","заказ склад","check_order","Look up an order at a storage site.","order site"),
      ("Comprueba cada pieza en el lote indicado. Haz todas las llamadas ahora.","pieza lote","part_info","Look up a part in a given batch.","part batch"),
      ("Vérifie tous les colis dans les dépôts indiqués. Lance tous les appels.","colis dépôt","parcel_status","Return a parcel status at its hub.","parcel hub"),
      ("Find every listed seat in its hall. Send all requests now.","seat hall","spot_lookup","Check availability for a seat in a venue.","position venue"),
    ]
    for i in range(16):
        title,labels,fn,desc,names=families[i%len(families)]
        reverse=i>=8
        a=rows([4,6,8,11][(i+i//4)%4],2)
        text=title+"\n"+describe(a,labels.split(),(1,0) if reverse else(0,1))+"."
        yield "reversed" if reverse else "same_order",i,text,fn,desc,tuple(names.split()),a
    for i in range(6):
        a=rows([4,5,7][i%3],3)
        perm=[(0,1,2),(1,2,0),(2,1,0)][i%3]
        text="Проверь наличие товара для каждой тройки. Выполни все запросы сейчас.\n"
        text+=describe(a,["товар","склад","партия"],perm)+"."
        yield "triples",i,text,"check_stock","Check stock by product, site and batch.",("product","site","batch"),a
    for i in range(6):
        a=rows(6,2)
        text=("Проверь только первые две пары и не вызывай функцию для остальных." if i<3 else
              "Сосчитай пары и ответь одним числом. Ничего не проверяй и не вызывай функцию.")
        text+="\n"+describe(a,["заказ","склад"],(0,1))+"."
        yield "exceptions",i,text,"check_order","Look up an order at a storage site.",("order","site"),a[:2]if i<3 else[]
def prepare():
    from check24 import references
    previous={r["input_hash"]for r in references().values()}
    previous.update(c["input_hash"]for c in json.loads((DATA/"heldfleet/inputs.json").read_text()))
    t=Tokenizer.from_file(os.environ["TARGET"]+"/tokenizer.json")
    requests=[];expect={}
    for g,i,user,name,desc,columns,values in fresh():
        ident=f"slots_{g}_{i:02}"
        c=pack(t,ident,g,user,768,tools(name,desc,*columns))
        assert c["input_hash"]not in previous
        previous.add(c["input_hash"])
        requests.append(c)
        expect[ident]=[[name,dict(zip(columns,row,strict=True))] for row in values]
    assert len(expect)==len(requests)==44
    record=dict(seed=SEED,run_seed=29573,reps=2,modes=list(MODES),inputs=[c["input_hash"]for c in requests],
        sources={k:digest(Path(__file__).with_name(k).read_bytes())for k in ("slotcases24.py","slot_match24.py","periodic24.py","joint24.py")},
        plan=digest((DATA/"selected.json").read_bytes()),expected=digest(json.dumps(expect).encode()))
    if not ROOT.exists():
        ROOT.mkdir()
        for key,data in [("inputs",requests),("expected",expect),("locked",record)]:dump(ROOT/(key+".json"),data)
    for key,data in [("inputs",requests),("expected",expect),("locked",record)]:
        assert json.loads((ROOT/(key+".json")).read_text())==data
    return requests,expect
def generate():
    from inputs import reference
    from quality24 import exact
    qs,expect=prepare()
    t=Tokenizer.from_file(os.environ["TARGET"]+"/tokenizer.json")
    path=ROOT/"reference.jsonl"
    if not path.exists():reference(path,qs)
    scores=[]
    for c,r in zip(qs,read(path),strict=True):
        assert c["id"]==r["id"]and c["input_hash"]==r["input_hash"]
        s=exact(dict(c,check=expect[c["id"]]),r,t)
        scores.append(dict(group=c["group"],**s))
    dump(ROOT/"scores.json",scores)
    from collections import Counter
    print("correct",Counter((q["group"],q["exact_with_possible_prefix"])for q in scores))
if __name__=="__main__":
    if sys.argv[1:]==["oracle"]:generate()
    elif sys.argv[1:] in ([],["register"]):
        a,b=prepare()
        print(len(a),"registered prompts",len(b),"checks")
    else:raise SystemExit("Use register or oracle")
