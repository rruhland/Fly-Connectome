"""CL623. Infer recurring sets of channels without a supplied dependency graph."""
from contextlib import contextmanager
from functools import lru_cache
from math import factorial,prod
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import visible_recall as previous
from .visible_recall import job,cuts,test,digest,worker

ROOT = Path('artifacts/cl623_factor_recall')
ROLES = ('original','independent','whole3','whole4','factor3','factor4','separate','permute')
FULL = (tuple(range(5)),)
SINGLE = tuple((i,) for i in range(5))
read = job.posterior
old_settings = job.settings


@lru_cache(None)
def partitions(n):
    if n==0:
        return ((),)
    result = []
    for p in partitions(n-1):
        result.append(p+((n-1,),))
        for i,g in enumerate(p):
            result.append(p[:i]+(g+(n-1,),)+p[i+1:])
    return tuple(result)


def prior(p):
    return prod(factorial(len(g)-1) for g in p)/factorial(sum(map(len,p)))


@lru_cache(64)
def learn(encoded):
    x = np.frombuffer(encoded,dtype=np.float64).reshape(-1,len(job.GRID),5)
    # Relative to uninformative observations, the mean likelihood per axis is one.
    x = .9*x*len(job.GRID)+.1
    recurrence = partitions(len(x))
    scores = {}
    for p in recurrence:
        scores[p] = np.prod([np.prod(x[list(g)],axis=0).mean(0) for g in p],axis=0)
    @lru_cache(None)
    def support(group):
        return sum(prior(p)*prod(scores[p][i] for i in group) for p in recurrence)
    candidates = partitions(5)
    values = [prior(p)*prod(support(g) for g in p) for p in candidates]
    ix = int(np.argmax(values))
    return candidates[ix],float(values[ix]/sum(values))


def infer(bank):
    return learn(np.asarray(bank,dtype=np.float64).tobytes())


def posterior(priors,likelihood):
    if not isinstance(priors,tuple):
        return read(priors,likelihood)
    values,groups = priors
    result = np.empty_like(likelihood)
    for g in groups:
        result[:,g] = read(values[:,:,g],likelihood[:,g])
    return result


def grouping(role,bank):
    if role=='separate':
        return SINGLE
    if role not in ('factor3','factor4','permute'):
        return FULL
    p,_ = infer(bank)
    if role=='permute':
        # A cyclic permutation preserves sizes and has no fixed channel.
        return tuple(tuple((i+1)%5 for i in g) for g in p)
    return p


def settings(slot,index):
    e = old_settings(slot,1)[1]
    return old_settings(slot,index)[0],e


def cases(slot,files):
    files.update((Path(__file__),Path(previous.__file__),previous.ROOT/'results.json'))
    openings = [item for item in cuts.cases(slot,files) if item[3]==0]
    assert len(openings)==6
    for i,item in enumerate(openings[3:]+openings[:1]):
        yield True,i,item
    i = 0
    for item in test.cases(slot,files):
        if item[3]>0:
            yield False,i,item
            i += 1
    assert i in (47,51,26,16)


def actors(slot,practice,index,case,train,limits,bank):
    _,p,t,_,r,_ = case
    tape = cuts.command(train,p,t,r)
    ref = p['obs'][t+job.K][3]
    if practice:
        gains = (*job.profiles(slot),old_settings(slot,0)[1])
        return [job.Actor('practice',tape,limits,ref,gains[index])]
    result = []
    for strength in settings(slot,index):
        for k in ROLES:
            memory = bank[:3] if k.endswith('3') else bank
            if k in ('original','independent'):
                memory = []
            a = job.Actor(k,tape,limits,ref,strength,memory)
            groups = grouping(k,memory)
            if groups!=FULL:
                a.reader.priors = a.reader.priors,groups
            result.append(a)
    return result


@contextmanager
def context():
    with patch.multiple(job,ROOT=ROOT,ROLES=ROLES,cases=cases,actors=actors,posterior=posterior,K=6,MASK=0):
        yield


if __name__=='__main__':
    with context():
        job.run(int(sys.argv[1]))
