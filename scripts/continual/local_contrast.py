"""CL872. Learn a local color direction while the object is held. Offline observer."""
from unittest.mock import patch
import numpy as np

from . import identity_gap, separation, release_identity


def direction(line, span, whiten):
    a,b = line[:span],line[-span:]
    difference = a.mean(axis=0)-b.mean(axis=0)
    if whiten:
        centered = np.vstack((a-a.mean(axis=0),b-b.mean(axis=0)))
        difference = np.linalg.solve(centered.T@centered/len(centered)+25*np.eye(3), difference)
    norm = np.linalg.norm(difference)
    return difference/norm if norm else difference


class Projection(separation.Flank):
    whiten = True
    axis = None

    def strip(self,image,a,b):
        line = super().strip(image,a,b)
        if line is None:
            return None
        if self.axis is None:
            self.axis = direction(line, round(.72*self.r), self.whiten)
        return (line@self.axis)[:,None]


class Difference(Projection):
    whiten = False


class Color(separation.Flank):
    def strip(self,image,a,b):
        line = super().strip(image,a,b)
        return None if line is None else line-line.mean(axis=1,keepdims=True)


METHODS = dict(original=separation.Flank,color=Color,mean=Difference,local=Projection)


class Shadow:
    def __init__(self,method):
        self.method = method
        self.observer = identity_gap.Identity()
        self.veto = release_identity.Release()
        self.first = self.checked = None
        self.locks = []
        self.candidates = []

    def observe(self,row,wrist,now):
        gap = self.observer.gap
        old = gap.lock
        # One serial observer per worker. The original guard calls this constructor on a new lock.
        with patch.object(separation,'Flank',METHODS[self.method]):
            note = self.observer.observe(row,wrist,now)
        lock = None if gap.lock is old else gap.lock
        if lock is not None:
            self.locks.append(dict(now=now,point=lock,
                                   contrast=[float(getattr(p,'contrast',0)) for p in gap.tips],
                                   good=[bool(p.valid) for p in gap.tips],
                                   axis=[getattr(p,'axis',None).tolist() if getattr(p,'axis',None) is not None
                                         else None for p in gap.tips]))
        if note['evidence']:
            self.candidates.append(note)
        result = self.veto.observe(now,row['stamp'],row['ball'],wrist,lock,note['verified'])
        if self.first is None and result is not None:
            self.first,self.checked = result['original'],result['either']
        return note

    def record(self):
        return dict(first=self.first,checked=self.checked,locks=self.locks,candidates=self.candidates)
