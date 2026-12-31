"""Compare complete output IDs first. Resample whole prompts with all repeats together."""
from collections import defaultdict,Counter
import sys,statistics
import numpy as np
from setup_model import DATA,digest,Path,json

def read(path):
    with path.open() as f:return [json.loads(x) for x in f]
def dump(path,x):path.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
