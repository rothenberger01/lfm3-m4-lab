"""Read-only source selection for bench/distill/train.py, standard library only."""
import argparse
import json
import os
from pathlib import Path
import re


def _roots(roots):
    if isinstance(roots,(str,os.PathLike)):
        roots=[roots]
    items=[Path(p).absolute() for p in roots]
    if not items or len(set(items))!=len(items):
        raise ValueError("Expected distinct teacher directories")
    return items


def _limits(counts,n):
    if counts is None:return [None]*n
    seq=list(counts)
    if len(seq)!=n or any(k is not None and (type(k)!=int or k<0) for k in seq):
        raise ValueError("Supply one nonnegative count or None per source")
    return seq


def _split(root,split,count):
    if count==0:return []
    folder=root/split
    if not folder.is_dir() or folder.is_symlink():
        raise ValueError("Missing or linked partition: "+str(folder))
    shards=sorted(folder.glob("[0-9]*.npz"))
    if not shards or (count is not None and count>len(shards)):
        raise ValueError("Insufficient data in "+str(folder))
    for i,f in enumerate(shards):
        if f.name!=f"{i:06d}.npz" or f.is_symlink() or not f.is_file():
            raise ValueError("Expected a contiguous sequence of regular archives")
    return shards[:count]


def _round_robin(groups):
    return [g[i] for i in range(max(map(len,groups),default=0)) for g in groups if i<len(g)]


def paths(roots,*,train_counts=None,val_counts=None,top=16):
    """Return two interleaved lists of original paths. No copies or links.

    Reading old archives never creates a lock, a staging area or a new
    manifest there. An omitted count means all available files in that split.
    """
    sources=_roots(roots)
    train_counts=_limits(train_counts,len(sources))
    val_counts=_limits(val_counts,len(sources))
    tr=[];va=[]
    reference=None
    identities=set()
    physical=set()
    for root,tn,vn in zip(sources,train_counts,val_counts):
        if tn==0 and vn==0:continue
        meta=root/"meta.json"
        if (root.is_symlink() or not root.is_dir() or meta.is_symlink() or
            not meta.is_file() or meta.stat().st_size>2**20):
            raise ValueError("Unexpected teacher directory: "+str(root))
        real=root.resolve()
        if real in physical:raise ValueError("Duplicate teacher directory")
        physical.add(real)
        m=json.loads(meta.read_text(encoding="utf-8"))
        if (m["version"]!=1 or m["tap_layers"]!=[2,6,10,18,22] or
            m["enable_thinking"] is not False or not 1<=top<=m["topk"]<=32):
            raise ValueError("Incompatible teacher geometry")
        weights={k:v for k,v in m["weights"].items() if not k.startswith("._")}
        if not weights or any(not re.fullmatch("[0-9a-f]{64}",v) for v in weights.values()):
            raise ValueError("Invalid target fingerprints")
        identity=(weights,m["tap_type"],m["anchor"],m["label"],m["teacher"],m["cap"])
        if reference is None:reference=identity
        elif identity!=reference:raise ValueError("Different targets, layouts or generation caps")
        edition=m.get("prompt_sha256")
        if edition is not None:
            if edition in identities:raise ValueError("Duplicate prompt edition")
            identities.add(edition)
        tr.append(_split(root,"train",tn))
        va.append(_split(root,"val",vn))
    train=_round_robin(tr)
    val=_round_robin(va)
    if not train or not val:raise ValueError("Provide both train and val data")
    return train,val


def relative(shard,roots):
    """Stable, location-independent input to the combined corpus hash."""
    f=Path(shard).absolute()
    sources=_roots(roots)
    try:i=sources.index(f.parent.parent)
    except ValueError as exc:raise ValueError("Unknown prompt source") from exc
    if f.parent.name not in ("train","val") or not re.fullmatch(r"[0-9]{6}\.npz",f.name):
        raise ValueError("Invalid shard path")
    prefix=f"source-{i:03d}/" if len(sources)>1 else ""
    return prefix+f.parent.name+"/"+f.name


def main():
    p=argparse.ArgumentParser()
    p.add_argument("roots",nargs="+",type=Path)
    p.add_argument("--train-counts",nargs="+",type=int)
    p.add_argument("--val-counts",nargs="+",type=int)
    p.add_argument("--top",type=int,default=16)
    a=p.parse_args()
    train,val=paths(a.roots,train_counts=a.train_counts,val_counts=a.val_counts,top=a.top)
    print(json.dumps(dict(sources=len(a.roots),train=len(train),val=len(val),
                          unique_paths=len({relative(f,a.roots) for f in train+val}))))


if __name__=="__main__":
    main()
