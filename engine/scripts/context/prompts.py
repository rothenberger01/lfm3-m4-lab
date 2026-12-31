"""Standalone, ordered, synthetic inputs. No hooks into the target decoder."""
import json, os, sys, random
from pathlib import Path
from setup_model import digest
from tokenizers import Tokenizer

EOS=124900
SEED=134011
SIZES=(512,2304,4095,4096,4352,8448,16640,32000)
def tok():
    return Tokenizer.from_file(os.environ["TARGET"]+"/tokenizer.json")
def item(tag,group,prompt,cap,t):
    ids=t.encode(prompt,add_special_tokens=False).ids
    return dict(id=tag,group=group,cap=cap,input_hash=digest(str(ids).encode()),tokens=ids)
