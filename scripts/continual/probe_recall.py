"""CL391. Remember what a longer response added to the short prefix."""
import numpy as np
from . import motor_dictionary as base

ROLES = ('soft','near','short','latest','omit','pooled')


class Recall:
    def __init__(self,ordinary,examples):
        self.full = base.Dictionary(ordinary,examples)
        self.dim = 20
        code = self.full.code[:,:self.dim]
        self.decoder = np.linalg.solve(code@code.T+np.eye(len(code)),code)
        self.memory = []

    def read(self,counts,role):
        assert role in ROLES and len(counts) in (5,33)
        key = base.key(counts)[:self.dim]-self.full.base[:self.dim]
        short = np.eye(5)+.2*(self.decoder@key).reshape(5,5)
        if len(counts)==33:
            long = self.full.read(counts)
            self.memory.append((key,long-short))
            return long
        entries = self.memory[:-1] if role=='omit' else self.memory
        if not entries or role=='short':
            return short
        keys,diff = map(np.stack,zip(*entries))
        if role=='latest':
            return short+diff[-1]
        if role=='pooled':
            return short+diff.mean(0)
        d = ((key-keys)**2).mean(1)
        if role=='near':
            return short+diff[np.argmin(d)]
        w = np.exp(-.5*d)
        return short+np.einsum('i,ijk->jk',w,diff)/(.05+w.sum())
