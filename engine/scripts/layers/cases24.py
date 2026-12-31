"""Fixed prompts. Generate the independent MLX reference in a process without any lab hooks."""
import os,sys,json,random
from pathlib import Path
from setup_model import LAB,DATA,digest

from tokenizers import Tokenizer

def pack(t,tag,group,user,limit,tools=None,capacity=4096):
    sys=""
    if tools:
        sys="<|im_start|>system\n<tools>\n"+"\n".join(json.dumps(z["function"],ensure_ascii=False) for z in tools)+"\n</tools><|im_end|>\n"
    prompt="<|startoftext|>"+sys+"<|im_start|>user\n"+user+"<|im_end|>\n<|im_start|>assistant\n<think></think>"
    ids=t.encode(prompt,add_special_tokens=False).ids
    if len(ids)+limit>capacity:raise ValueError(f"{len(ids)} input + {limit} output exceeds {capacity} tokens")
    return dict(id=tag,group=group,prompt=prompt,tokens=ids,tools=tools,cap=limit,input_hash=digest(str(ids).encode()))
