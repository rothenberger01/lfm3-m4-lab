"""Observer of this process's memory ledger and system thermal state."""
from ctypes import CDLL,c_int64,c_int
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def library():
    lib=CDLL(str(Path(__file__).resolve().parents[1]/'bin'/'telemetry.dylib'))
    lib.footprint_peak.restype=c_int64
    lib.footprint_current.restype=c_int64
    lib.thermal_state.restype=c_int
    return lib


def state():
    return {0:"nominal",1:"fair",2:"serious",3:"critical"}.get(library().thermal_state(),"unknown")


def memory():
    peak=library().footprint_peak()
    current=library().footprint_current()
    return {"physical_peak_bytes":peak if peak>0 else None,
            "physical_current_bytes":current if current>0 else None}
