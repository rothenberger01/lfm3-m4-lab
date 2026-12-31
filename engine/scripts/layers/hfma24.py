"""An optional exact affine half FMA for tiles on which s, b AND W fit."""
from transforms import once
import re
def fast(p):
    at=p.rindex("    uint4 ww[NT];")
    before=p[:at];fast=p[at:]
    fast=fast.replace("float2 sc[NT],off[NT];","half2 sc[NT],off[NT];").replace(
        "float sc[NT],off[NT];","half sc[NT],off[NT];")
    fast=fast.replace("off[t]=fma(float2(-1024.f),sc[t],as_type<float2>(sb&0xffff0000u));",
                      "off[t]=half2(as_type<float2>(sb&0xffff0000u));")
    fast=fast.replace("off[t]=fma(-1024.f,sc[t],as_type<float>(sb&0xffff0000u));",
                      "off[t]=half(as_type<float>(sb&0xffff0000u));")
    fast=fast.replace("sc[t]=as_type<float2>(sb<<16);","sc[t]=half2(as_type<float2>(sb<<16));")
    fast=fast.replace("sc[t]=as_type<float>(sb<<16);","sc[t]=half(as_type<float>(sb<<16));")
    assert "off[t]=half"in fast and "sc[t]=half"in fast
    at=fast.index("                float2 w=fma(")
    end=fast.index(";",at)+1
    line=fast[at:end]
    line=line.replace("float2 w=fma(float2(as_type<half2>(val)),","half2 w=fma(as_type<half2>(val)-1024.0h,").replace("float2(","half2(")
    assert "half2 w=fma" in line
    return before+fast[:at]+line+fast[end:]
