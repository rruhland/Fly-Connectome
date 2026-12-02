"""Measure out-of-sample contacts and legal returns on a larger common cohort."""
from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt388_direct_transfer as study, tt395_relative_policy as relative
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt403_direct_coverage')
PLAN=ROOT/'active-plan.json'
N=32
LAW=study.law


def assign():
    if PLAN.exists():
        return _read(PLAN)
    source=LAW.h.old.base.low.pool
    raw=source.measured_launches(LAW.G.FEEDS)
    _,_,used,denied,bounds,_=source.reference.candidate_pool()
    for file in LAW.G.manifests(before=403):
        for row in LAW.G.fresh.records(_read(file)):
            ident=row.get('id',row.get('release'))
            if isinstance(ident,int):denied.add(ident)
            used.update(row[k] for k in ('seed','reply_seed') if isinstance(row.get(k),int))
    rng=np.random.default_rng(403021226)
    pool=sorted(source.eligible(raw,denied,bounds),key=lambda i:source.rotate(raw[i])['pos_x'])
    ids=[int(i) for group in np.array_split(pool,4) for i in rng.choice(group,N//4,replace=False)]
    rng.shuffle(ids)
    def seed():
        while True:
            k=int(rng.integers(1,2**30))
            if k not in used:
                used.add(k);return k
    cards=[dict(source.card(i,'full',j,seed()),opening='random',profile='reach',reply_seed=seed())
           for j,i in enumerate(ids)]
    plan=dict(assessment=cards,shots={str(i):source.rotate(raw[i]) for i in ids},cap=LAW.G.CAP,
              relative_weights=_hash(relative.POLICY),raw_weights=_hash(LAW.G.MP.BANK),
              draw_seed=403021226,eligible_count=len(pool))
    ROOT.mkdir(parents=True,exist_ok=True);_write(PLAN,plan)
    return plan


@contextmanager
def relative_actor():
    def play(*args,**kwargs):
        actor=relative.Relative(args[9],np.asarray(args[6]))
        return relative.residual.original.play(actor)(*args,**kwargs)
    with (patch.object(LAW.G,'ContinuePlayer',relative.residual.original.Checkpoint),
          patch.object(LAW.G.MP,'play',play)):
        yield


def run(role):
    deck=assign()
    if deck['relative_weights']!=_hash(relative.POLICY) or deck['raw_weights']!=_hash(LAW.G.MP.BANK):
        raise ValueError('Candidate was changed after allocation')
    with (patch.object(LAW,'seal',lambda:{'full_active':deck}),
          patch.object(LAW,'ROOT',ROOT),patch.object(LAW,'N',N),
          relative_actor() if role=='relative' else study.use_raw_field()):
        return study.benchmark.play(LAW.SOURCE,ROOT/f'{role}.json.gz','mixed')


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('role',choices=('assign','raw','relative'))
    a=p.parse_args()
    assign() if a.role=='assign' else run(a.role)
