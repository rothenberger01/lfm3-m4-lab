"""Build a self-contained local training corpus from synthetic prompts only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
import numpy as np

from distill_prompts import prompts
from shard_io import LIMIT,TASK,Store,read_shard,validate
from teacher_native import TAP_LAYERS,NativeTeacher


def emit(**values):
    print(json.dumps(values,allow_nan=False,ensure_ascii=False),flush=True)


def fingerprint(root):
    files=sorted(f for f in root.glob("*.safetensors") if not f.name.startswith("."))
    if not files:
        raise FileNotFoundError("No local MLX safetensors found")
    result={}
    for p in files+[root/x for x in ("config.json","tokenizer.json","tokenizer_config.json")]:
        if not p.is_file():
            raise FileNotFoundError(p.name)
        h=hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda:f.read(4*1024**2),b""):
                h.update(chunk)
        result[p.name]=h.hexdigest()
    return result


def partition(store,teacher,split,goal,questions,opt):
    existing=sorted((store.root/split).glob("[0-9]*.npz"))
    if existing!=[store.output(split,i) for i in range(len(existing))]:
        raise ValueError("Shard numbering has gaps")
    rows=total=prefix=files=0
    for i,text in enumerate(questions):
        if rows>=goal and i>=len(existing):
            break
        prompt=teacher.prompt(text)
        rec=store.output(split,i)
        start=perf_counter()
        if i<len(existing):
            item=read_shard(rec,k=opt.topk,prompt=prompt,cap=opt.cap)
            stat=dict(resumed=True,bytes=rec.stat().st_size)
        else:
            item,stat=teacher.generate(prompt,opt.cap)
            validate(item,k=opt.topk,prompt=prompt,cap=opt.cap)
            stat.update(store.put(split,i,item,opt.compress))
        n=int(item["output_len"])
        rows+=n-1
        prefix+=len(prompt)
        total+=n
        files+=1
        emit(split=split,index=i,lang="en" if i%2 else "ru",prompt_len=len(prompt),output_len=n,
             rows=rows,goal=goal,total_bytes=store.used,seconds=perf_counter()-start,**stat)
        del item
    if rows<goal or files<len(existing):
        raise ValueError("Ran out of available instructions in this partition")
    emit(summary=split,files=files,teacher_rows=rows,output_tokens=total,prompt_tokens=prefix,
         stored_states=prefix+rows,allocated_total_bytes=store.used)
    return rows


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,default=TASK/"distill-v1")
    ap.add_argument("--train",type=int,default=36000,help="Usable next-token teacher rows")
    ap.add_argument("--val",type=int,default=4096)
    ap.add_argument("--cap",type=int,default=256)
    ap.add_argument("--topk",type=int,default=32,choices=range(16,33))
    ap.add_argument("--mode",default="foldz1",choices=("foldz1","envelope","envelope2","burst6"))
    ap.add_argument("--compress",type=int,default=1,choices=range(10))
    ap.add_argument("--limit",type=int,default=LIMIT,help="Dataset byte budget, never above 4 GB")
    opt=ap.parse_args()
    if min(opt.train,opt.val)<0 or opt.train+opt.val<1 or not 16<=opt.cap<=768 or opt.limit<=0:
        ap.error("Require positive corpus size, 16..768 tokens per answer and a positive byte limit")
    texts=prompts()
    for split in ("train","val"):
        if getattr(opt,split)>len(texts[split])*(opt.cap-1):
            ap.error("Requested too many usable rows at this token cap")
    store=Store(opt.out,opt.limit)
    goals=opt.train+opt.val
    # Estimate with 48 prefix tokens per record. The actual cap is checked
    # against the encoded size and free space before EVERY write.
    count=(goals+opt.cap-2)//(opt.cap-1)+1
    estimate=(goals+48*count)*20480+goals*(opt.topk*6+4)+count*4096
    emit(out=str(store.root),settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(opt).items()},
         available_prompts={k:len(v) for k,v in texts.items()},free_bytes=store.initial_free,
         estimated_uncompressed_bytes=estimate,existing_bytes=store.used,limit=store.limit)
    with store:
        meta=dict(version=1,weights=fingerprint(Path(os.environ["TARGET"])),
                  source="original synthetic RU and EN instructions",tap_layers=list(TAP_LAYERS),
                  mode=opt.mode,cap=opt.cap,topk=opt.topk,enable_thinking=False,
                  teacher="MLX affine Q4 greedy via Native",tap_type="BF16 bits in uint16",
                  anchor="t=prompt_len+r",label="top_ids[r,0]=tokens[t+1]")
        store.meta(meta)
        emit(meta=meta)
        teacher=NativeTeacher(opt.topk,opt.mode)
        rows=0
        for split in ("val","train"):
            goal=getattr(opt,split)
            if goal:
                rows+=partition(store,teacher,split,goal,texts[split],opt)
        emit(complete=True,teacher_rows=rows,allocated_bytes=store.used)


if __name__=="__main__":
    main()
