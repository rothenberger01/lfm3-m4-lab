"""Causal, local LFM3 test. Only prompt IDs, tool schemas and generated history reach a proposer.
No function is ever executed. The online worker has no access to stored completions.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

from tokenizers import Tokenizer
from lookup import RequestGuide
from records_guide import RecordPattern, labeled, records_from_text

EOS = 124900

T = Tokenizer.from_file(str(Path(os.environ["TARGET"])/"tokenizer.json"))
def decode(ids):
    return T.decode(ids,skip_special_tokens=False)

def row_hint(prompt,tools):
    """Early guess only for explicit named columns in a single declared function.
    No per-test field names, no user data from outside this request."""
    if not tools or len(tools)!=1 or tools[0].get("type")!="function":
        return []
    f=tools[0]["function"]
    cols=list(f["parameters"].get("properties",{}))
    if not cols or set(cols)!=set(f["parameters"].get("required",[])):
        return []
    user=decode(prompt).rsplit("<|im_start|>user",1)[-1].split("<|im_end|>",1)[0]
    tables=records_from_text(user)
    rows=None
    for names,table in tables:
        if names and set(cols)==set(names):
            rows=[[row[names.index(c)] for c in cols] for row in table]
            break
    if not rows:
        groups=labeled(user)
        if any(c.casefold() not in groups for c in cols):
            return []
        tracks=[groups[c.casefold()] for c in cols]
        if len({len(g)for g in tracks})!=1:
            return []
        spans=[p for row in zip(*tracks)for p,_ in row]
        if spans!=sorted(spans) or len(spans)!=len(set(spans)):
            return []
        rows=[[v for _,v in row]for row in zip(*tracks)]
    if not 2<=len(rows)<=64 or not all(v and not set("<>\n")&set(v) for row in rows for v in row):
        return []
    calls=[]
    for row in rows:
        parts=["<tool_call>",f'<function={f["name"]}>']
        for c,v in zip(cols,row):
            parts += [f"<parameter={c}>",v,"</parameter>"]
        calls.append("\n".join(parts+["</function>","</tool_call>"]))
    return T.encode("\n\n".join(calls),add_special_tokens=False).ids+[EOS]

def now():
    return perf_counter_ns()/1e6
