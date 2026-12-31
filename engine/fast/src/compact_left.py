"""Recover target and draft embedding values from the x1..x4 output head.

Use this body only with the full vocabulary stored by transpose_pack(...,
gated=False, stream=True). The calling interface and subsequent BF16 RMS
operations are identical to the native graph. No second head allocation.
"""
from pathlib import Path


def lookup():
    return Path(__file__).with_suffix(".metal").read_text()


def compact_embedding(draft=False,split=False):
    if split:
        raise ValueError("The x1..x4 lookup requires the full, single-plane vocabulary allocation")
    if draft:
        from draft_ops import TOKENS
        raw=TOKENS
    else:
        from native_ops import EMBED
        raw=EMBED.replace("uint start=IDS[row]*2048+k;","uint token=IDS[row];\nuint start=token*2048+k;")
    prefix=raw[:raw.index("uint start=")]
    rest=raw[raw.index("half4 h;" if draft else "using B4="):]
    packed=lookup().replace("CHUNK","ch" if draft else "g")
    if not draft:
        packed=packed.replace("T s=as_type","T qscale=as_type")
        rest=rest.replace("scale*d+bias","qscale*d+b")
    return prefix+packed+rest
