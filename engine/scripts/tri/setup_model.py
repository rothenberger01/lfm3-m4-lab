"""Shared inputs for a single, verified M8 stream. The archived code stays read-only."""
import os, json, hashlib
from types import SimpleNamespace
from pathlib import Path
import numpy as np

LAB=Path(__file__).resolve().parents[2]
FAST=Path(os.environ["FASTSRC"]).parent
SCRATCH=Path(os.environ["SCRATCH"])
WORK=Path(os.environ["MW"])
DATA=Path(os.environ["ART"])
def digest(b):return hashlib.sha256(b).hexdigest()

def settings():
    meta=json.loads((LAB/"data/ane/quick/meta.json").read_text())
    p=SimpleNamespace(**meta["params"])
    p.model=os.environ["TARGET"]
    calibration=os.environ.get("TASOR_CALIBRATION")
    p.draft_calibration=calibration or None
    assert (p.block,p.tree,p.cycles,p.temp,p.mode)==(8,7,3,1.15,"triple28")
    return p

def load():
    import mlx_lm, mlx.core as mx
    mx.set_cache_limit(32<<20)
    return mlx_lm.load(os.environ["TARGET"])

def quick():
    import native
    p=settings()
    lm,tok=load()
    q=native.NativeEngine(lm,p,tok)
    g=q.v.g
    base=g.names["draft_ctx"]
    assert [i[0] for i in g.launches[base:base+5]]==["dtaps","d_pack_2048_10240_8_32_p8x4",
                 "dnorm","d_pack_5120_2048_8_32_p8x4","dkv"]
    assert g.names["draft_block"]==base+5
    return q
