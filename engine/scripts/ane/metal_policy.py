"""Route an MLX/Metal request between four serial verifiers without copying KV caches.

Never run two command lists concurrently. Graph.mirror() retains the very same
Metal buffer objects. Reuse *only* the original graph's immutable larger weights
and the four specifically identified, same-size K/V state buffers. All row
scratch, control words and convolution histories are local to their own size.
"""
import argparse
from collections import Counter
from metal_chooser import WIDTHS,bucket,Policy,ConfirmedPrefix
from hashlib import sha256
from pathlib import Path
import json,os,statistics,sys,time
from types import SimpleNamespace

import numpy as np
import mlx.core as mx
import mlx_lm
from mlx_lm.generate import generate_step,generation_stream

from measure import now,EOS,row_hint
from engine import frequencies,prefill
from drafter import DFlash2,greedy_path
from metal_graph import Graph,ptr
from process_metrics import state,memory
import native

MODES=("4","8","12","16","auto","plan")
class Pool:
    def __init__(self):
        self.root=None
        self.constants={}
        self.shared={}
        self.sizes=[k*4*(4096+16)*128*2 for k in (11,11,5,5)]
        self.reused=0

    def factory(self,indirect=False,hint=0,placement=0):
        assert not (indirect or hint or placement)
        if self.root is None:
            g=Graph(indirect,hint=hint,placement=placement)
        else:
            g=self.root.mirror()
            g.sources={}
            g.launches=[]
            g.names={}
            g.sizes=self.root.sizes.copy()
            g.constants=self.root.constants.copy()
            g.dispatched=0
        # Graph.mirror copies the Python object too. Do not reuse closures
        # bound to a previous native handle.
        g.cache_ids=[]
        g.borrowed=set()
        def allocate(n,data=None):
            if data is None and n in self.sizes:
                j=len(g.cache_ids)
                assert n==self.sizes[j]
                if self.root is None:
                    buf=Graph.bytes(g,n)
                    self.shared[j]=buf
                else:
                    buf=self.shared[j]
                    assert g.sizes[buf]==n and ptr(self.root.g,buf)==ptr(g.g,buf)
                g.cache_ids.append(buf)
                return buf
            if data is None or n<65536:
                return Graph.bytes(g,n,data)
            key=n,sha256(memoryview(data).cast("B")).digest()
            if self.root is None:
                buf=Graph.bytes(g,n,data)
                self.constants[key]=buf
                return buf
            buf=self.constants.get(key)
            if buf is None or buf not in self.root.constants:
                return Graph.bytes(g,n,data)
            assert g.sizes[buf]==n and ptr(self.root.g,buf)==ptr(g.g,buf)
            g.borrowed.add(buf)
            self.reused+=n
            return buf
        g.bytes=allocate
        return g

    def construct(self,lm,d,width):
        conf=SimpleNamespace(block=width,tree=width-1,temp=1.15,vocab=65536,k=16,pad=True,
                             correction=.6,mass=.4,device_draft=True,cycles=0,ngram=3,demand=0,
                             reuse=0,draft_layout="raw",draft_residual="rescue",guide="none")
        # Only this single-threaded local process sees the temporary factory.
        saved=native.Graph
        try:
            native.Graph=self.factory
            v=native.Verifier(lm,width,"guard4",dual=width>=8,
                              draft=(d,conf) if d is not None else None)
        finally:
            native.Graph=saved
        g=v.g
        assert g.cache_ids==[v.kc,v.vc]+([v.device.k,v.device.val] if d is not None else [])
        assert g.borrowed.issubset(g.constants), "mutable storage aliased"
        if self.root is None:
            self.root=g
        else:
            assert sum(g.sizes[x]for x in g.borrowed)>900_000_000
        del g.bytes
        v.short=g.view(v.conv,np.uint16,(13,width+6,2048))[:,:6]
        return v
