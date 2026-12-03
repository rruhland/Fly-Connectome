"""Carry one recurrent direct motor readout through new points with limited live teaching."""
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt423_state_history as base
from .tt4_transfer_trial import _hash, _read, _write

assay = base.assay
lesson = assay.lesson
ROOT = Path('artifacts/tt425_carried_history')
PLAN = ROOT/'protocol.json'
BLOCKS = tuple(f'practice-{j+1}' for j in range(6))


def assign():
    if PLAN.exists():
        return _read(PLAN)
    ROOT.mkdir(exist_ok=True,parents=True)
    pool=assay.center.mixed.h.old.base.low.pool
    raw=pool.measured_launches(assay.G.FEEDS)
    _,_,seeds,denied,bounds,_=pool.reference.candidate_pool()
    for path in assay.G.manifests(before=425):
        for row in assay.G.fresh.records(_read(path)):
            idx=row.get('id',row.get('release'))
            if isinstance(idx,int):
                denied.add(idx)
            seeds.update(row[k] for k in ('seed','reply_seed') if isinstance(row.get(k),int))
    rng=np.random.default_rng(4251203)
    ids=sorted((i for i in pool.eligible(raw,denied,bounds) if i%16==2),key=lambda i:pool.rotate(raw[i])['pos_x'])
    qs=[rng.permutation(g)[:12].tolist() for g in np.array_split(ids,4)]
    if any(len(g)!=12 for g in qs):
        raise ValueError('Need 12 releases in each quartile')
    def seed():
        while (v:=int(rng.integers(1,2**30))) in seeds:
            pass
        seeds.add(v)
        return v
    decks={}
    for i,stage in enumerate((*BLOCKS,'assessment')):
        selected=[q[i] for q in qs] if stage in BLOCKS else [v for q in qs for v in q[6:]]
        rng.shuffle(selected)
        cards=[dict(pool.card(v,'full',j,seed()),opening='random',profile='reach',reply_seed=seed()) for j,v in enumerate(selected)]
        deck=dict(assessment=cards,shots={str(v):pool.rotate(raw[v]) for v in selected},cap=assay.G.CAP)
        _write(ROOT/(stage+'-plan.json'),deck)
        decks[stage]=deck
    plan=dict(decks=decks, start=_hash(base.MODEL), previous_fit=_hash(base.PLAN),
              decision='Carry one decoder through 24 new physical wider games. Use the established limited live '
                       'practice coach. Update every four games using actual rewarded motions with a powered answer. '
                       'Keep previous normal equations. Compare before and after on all 24 new teacher-free games.')
    _write(PLAN,plan)
    return plan


def stats(x,y,w):
    return x.T@(w[:,None]*x),x.T@(w[:,None]*y)


def course():
    plan=assign()
    x,y,w,_=base.examples(_read(path) for path in base.sources())
    gram, rhs=stats(x,y,w)
    gram+=3.*np.eye(len(gram))
    current=base.MODEL
    with np.load(current) as z:
        if not np.allclose(np.linalg.solve(gram,rhs),z['coef'],atol=1e-10,rtol=0):
            raise ValueError('Old examples do not reconstruct the actual starting controller')
    for stage in BLOCKS:
        with (patch.object(lesson,'ROOT',ROOT),patch.object(lesson,'BLOCKS',BLOCKS),
              patch.object(lesson,'seal',lambda:plan),patch.object(lesson,'Carried',base.Pupil),
              patch.object(assay.center,'central_draw',assay.wider.wider.STOCK_DRAW)):
            tape, path=lesson.exposure(stage,'learn',current)
        x,y,w,_=base.examples([tape])
        if len(x):
            delta,targets=stats(x,y,w)
            gram+=delta
            rhs+=targets
        next_model=ROOT/(stage+'-readout.npz')
        coef=np.linalg.solve(gram,rhs)
        if next_model.exists():
            with np.load(next_model) as z:
                if not np.allclose(z['coef'],coef,atol=1e-10,rtol=0):
                    raise ValueError('Changed carried endpoint')
        else:
            np.savez_compressed(next_model,coef=coef)
        _write(ROOT/(stage+'-update.json'),dict(before=_hash(current),after=_hash(next_model),tape=_hash(path),
               actual_rows=len(x),scores=assay.points(tape).tolist()))
        current=next_model


def exam(role):
    plan=assign()
    source=base.MODEL if role=='entry' else ROOT/(BLOCKS[-1]+'-readout.npz')
    if role=='trained' and _hash(source)!=_read(ROOT/(BLOCKS[-1]+'-update.json'))['after']:
        raise ValueError('Missing carried endpoint')
    pinned=dict(source=_hash(assay.wider.MODEL),decks={'assessment':_hash(ROOT/'assessment-plan.json')})
    with patch.object(assay,'ROOT',ROOT), patch.object(assay,'enroll',lambda:pinned),patch.object(assay,'Trim',lambda _:base.Pupil(source)):
        doc=assay.run('assessment',role,None)
    if doc['cards']!=plan['decks']['assessment']['assessment']:
        raise ValueError('Wrong assessment assignment')


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='assign':
        assign()
    elif mode=='course':
        course()
    elif mode in ('entry','trained'):
        exam(mode)
