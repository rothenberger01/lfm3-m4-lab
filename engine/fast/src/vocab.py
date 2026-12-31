"""Demand-fill a few draft vocabulary slots with tokens from the current request.

All gathers select the ORIGINAL tied Q4 target rows. The permanent, full
verification vocabulary remains read-only. Reset exactly restores previous slots.
"""
import os
import numpy as np

class DemandVocab:
    def __init__(self,draft,head,ids,original,budget):
        g=draft.g
        v=g.view(ids,np.int32)
        if not 1<=budget<=min(len(v)-140,4096):raise ValueError("Use 1..4096 dynamic slots and at least 140 permanent ones")
        order=np.load(os.environ["FREQ"],allow_pickle=False)
        f=np.zeros(128000,dtype=np.float64)
        f[:len(order)]=order;f[124893:]=np.inf
        self.slots=np.argsort(f[v],kind="stable")[:budget]
        self.ids=v
        self.head=[g.view(i,typ,(len(v),-1)) for i,typ in zip(head,[np.uint32,np.float16,np.float16])]
        self.target=[g.view(i,typ,(128000,-1)) for i,typ in zip(original,[np.uint32,np.uint16,np.uint16])]
        self.normal=v[self.slots].copy()
        self.initial=[x[self.slots].copy() for x in self.head]
        self.present=np.zeros(128000,dtype=np.uint8)
        self.present[v]=1
        self.cursor=0
        self.writes=0
    def reset(self,prompt):
        slots=self.slots
        self.present[self.ids[slots]]=0
        self.present[self.normal]=1
        self.ids[slots]=self.normal
        for w,c in zip(self.head,self.initial):w[slots]=c
        self.cursor=self.writes=0
        self.update(prompt)
    def update(self,ids):
        if self.cursor==len(self.slots):return
        use=[]
        for token in ids:
            if not self.present[token]:
                self.present[token]=1;use.append(token)
                if self.cursor+len(use)==len(self.slots):break
        if not use:return
        slots=self.slots[self.cursor:self.cursor+len(use)]
        self.cursor+=len(use)
        self.writes+=len(use)
        self.present[self.ids[slots]]=0
        self.ids[slots]=use
        self.head[0][slots]=self.target[0][use]
        for j in (1,2):
            self.head[j][slots]=(self.target[j][use].astype(np.uint32)<<16).view(np.float32).astype(np.float16)
