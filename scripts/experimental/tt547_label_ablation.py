"""Isolate the target label from the paid-data selection in TT547's archive result."""
from time import process_time
from pathlib import Path
from statistics import mean
import numpy as np
from scipy.spatial import cKDTree
from . import tt547_signed_innovation as E
from .tt4_transfer_trial import _hash, _read, _write

OUT=E.ROOT/'label-isolation.json'


def isolate():
    t=process_time();p=E.seal();d=E.data(p);result=[]
    for fold in p['folds']:
        train=~np.isin(d["group"],fold)
        ev=np.flatnonzero(~train&(d["phase"]>=0))
        ref=np.empty((len(ev),5));signed=np.empty_like(ref)
        for age in range(5):
            j=train&d["train"]&(d["phase"]==age)
            keys=d["key"][j];tree=cKDTree(keys)
            labels=np.c_[d["D"][j],d["r"][j]]
            rows=np.flatnonzero(d["phase"][ev]==age)
            for z in np.array_split(rows,max(1,(len(rows)+255)//256)):
                f=ev[z]
                v=E.local(d["key"][f],keys,tree,labels)
                args=(d["ref"][f],d["stride"],d["lo"],d["hi"])
                ref[z]=E.limit_target(d["cheap"][f]+v[:,:5],*args)
                signed[z]=E.limit_signed(d["base"][f]+v[:,5:],*args)
        for i in fold:
            inc=d["group"][ev]==i
            r=dict(id=int(d["ids"][i]));result.append(r)
            for k,m in dict(first=inc&(d["phase"][ev]==0),
                            late_first=inc&d["late"][ev]&(d["phase"][ev]==0),
                            late_all=inc&d["late"][ev]).items():
                a,b,c=d["u"][ev[m]],ref[m],signed[m]
                r[k]=dict(clocks=len(a),rms=[float(np.mean((a-v)**2)**.5) for v in (b,c)],
                          strong_wrong=[int(((abs(a)>.13)&(a*v<-.013)).sum()) for v in (b,c)])
    pooled={k:dict(n=sum(r[k]['clocks'] for r in result),
                   rms=[mean(r[k]['rms'][j] for r in result) for j in range(2)],
                   wrong=[sum(r[k]['strong_wrong'][j] for r in result) for j in range(2)],
                   n_release_improved=sum(r[k]['rms'][1]<r[k]['rms'][0] for r in result))
            for k in ('first','late_first','late_all')}
    original=_read(E.RESULT)
    for label, key in (('first','phase0'),('late_first','late_phase0'),('late_all','late_paid')):
        if not np.isclose(pooled[label]['rms'][1],original['overall'][key]['rms'][1],atol=1.e-12):
            raise ValueError("Primary signed comparator changed")
    Z=dict(schema='tt547-posthoc-target-label-only-ablation',labels=['desired-reference residual','physically issued signed residual'],
           equal_paid_examples=True,release_disjoint=True,no_native_interaction=True,
           primary_result_sha256=_hash(E.RESULT),protocol_sha256=_hash(E.PLAN),source_sha256=_hash(Path(__file__)),
           results=pooled,rows=result,cpu_s=process_time()-t)
    _write(OUT,Z);print(pooled,flush=True)


if __name__=='__main__':
    isolate()
