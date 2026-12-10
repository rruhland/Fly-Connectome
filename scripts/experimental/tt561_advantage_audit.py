"""Recount enacted signs, non-material cases and preserved true paid ties."""
from collections import Counter, defaultdict
from statistics import median
from pathlib import Path

from . import tt561_signed_advantage as A
from .tt4_transfer_trial import _hash,_read,_write

OUT=A.ROOT/'summary.json'


def summarize(rows):
    C=Counter();D=defaultdict(Counter);details=[]
    for r in rows:
        key=f"{r['width']}/{r['depth']}"
        D[key][r['kind']]+=1;C[r['kind']]+=1
        if r['cue']:
            D[key]['movement_requested']+=r['cue']['use']
            C['movement_requested']+=r['cue']['use']
        if r['material']:
            C['material_issued']+=1
        if r['value'] is None:continue
        v=r['value'];o=r['old'];n=r['candidate']
        z='gains:current' if v==1. else 'gains:next' if v>0. else 'loss:current' if v==-1. else (
            'loss:next' if v<0. else 'tie:both-paid' if o['legal'] and n['legal'] else 'tie:both-missed')
        C[z]+=1;D[key][z]+=1
        if v:
            details.append({k:r[k] for k in ('id','leg','width','depth','old','candidate','value',
                                             'command_max','encoder_max')})
    motion=[r for r in rows if r['material']]
    return dict(counts=dict(C),by_width_depth={k:dict(v) for k,v in D.items()},
                material_medians=dict(command=median(r['command_max'] for r in motion) if motion else None,
                encoder_rad=median(r['encoder_max'] for r in motion) if motion else None),signed_effects=details)


def run():
    p=A.seal();m=_read(A.TRAIN)
    if not m['complete'] or m['protocol_sha256']!=_hash(A.PLAN):
        raise ValueError('The paired signed course did not complete')
    H=_read(A.RESULT) if A.RESULT.exists() else None
    sources=dict(practice=_hash(A.TRAIN))
    q=dict(protocol_sha256=_hash(A.PLAN),practice=summarize(m['rows']))
    if H:
        if H['training_sha256']!=_hash(A.TRAIN):raise ValueError('Different frozen advantage fit')
        sources['held']=_hash(A.RESULT);q['held']=summarize(H['rows']);q['gate']=H['gate'];q['advance']=H['advance']
    q['source_sha256']=sources
    q['time_cpu_s']={stage:{role:sum(_read(A.output(stage,i,role))['cpu_s'] for i in range(len(x)))
                    for role in W} for stage,x,W in [('practice',p['practice'],('old','probe')),
                      *([('held',p['held'],('old','learned'))] if H else [])]}
    _write(OUT,q)
    print('TT561 practice',q['practice']['counts'],flush=True)
    if H:print('TT561 held',q['held']['counts'],q['gate'],flush=True)


if __name__=='__main__':
    run()
