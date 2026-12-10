"""Freeze both conditional readouts without opening any repeated-reply held files."""
from pathlib import Path
from unittest.mock import patch

from . import tt582_downstream_practice as P, tt582_downstream_fit as F
from .tt4_transfer_trial import _read, _write, _hash

DEST=P.ROOT/'frozen-held-predictions.json'


def seal():
    p=P.check();base=F.seal()
    training=[r for r in p['cases']if r['phase']=='fit']
    held=[r for r in p['cases']if r['phase']=='held']
    with patch.object(P,'check',lambda:dict(p,cases=training)):
        q=F.load_rows()
    if len(q)!=len(training):
        print('TT582 physical training not yet settled',len(q),'/',len(training),flush=True)
        return
    q=[r for r in q if all(s['credit']is not None for s in r['games'][0]['options'].values())]
    common=F.physical_common({r['id']for r in held})
    m={k:F.estimate(q,n)for k,n in [('one',1),('many',P.N_SEEDS)]}
    features=[P.motor.cue(_read(Path(r['original_files']['stock']))['cut']).tolist()for r in held]
    out=dict(phase=_hash(P.PLAN),fit_protocol=_hash(F.FIT_PLAN),models=m,immediate=common,
        held_ids=[r['id']for r in held],expected_by_public_cue={k:[list(F.Value(w,common).choose(f))for f in features]
                                for k,w in m.items()},
        scope='Reads all registered actual training outcomes, no repeated-future held files. Earlier '
              'current stock cut from same physically verified source provides only the public held cue.')
    if DEST.exists()and _read(DEST)!=out:raise ValueError('Already committed held predictions changed')
    if not DEST.exists():_write(DEST,out)
    print('TT582 frozen ahead of held',_hash(DEST),
          {k:[x[0]for x in z]for k,z in out['expected_by_public_cue'].items()},flush=True)


if __name__=='__main__':
    seal()
