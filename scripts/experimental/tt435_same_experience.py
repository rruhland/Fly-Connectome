"""Separate the archive from the identical later physical experience."""
from argparse import ArgumentParser
from multiprocessing import Value
from pathlib import Path

from . import tt435_innovation_confirmation as t, tt435_sequential_effects as s
from . import tt435_effect_report as grade, tt435_encoder_compat as comp
from .tt4_transfer_trial import _hash,_read,_write

ROOT=t.ROOT/'attribution'
PLAN=ROOT/'protocol.json'
OUT=ROOT/'same-new-only.json.gz'


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(k))!=v for k,v in p['pins'].items()):raise ValueError('Different fixed new experience')
        return p
    p=dict(pins={str(f):_hash(f) for f in (Path(__file__),t.PLAN,t.source('carried'),s.ARCHIVE,
                                          t.ROOT/'pooled.json.gz',t.ROOT/'archive.json.gz')},
           description='Post-confirmation causal data attribution on the same 24 already examined assignments. The only '
                       'difference from the already physically examined pooled carried actor is removal of all old archived '
                       'observations, keeping exactly the same 25 novel paired outcomes and 25 new body effects. Same '
                       'dense action-effect fit and current encoder rail arithmetic. No relearning from the repeated exam. '
                       'Tests contribution of prior with common new experience, not natural cold sample acquisition.')
    ROOT.mkdir(exist_ok=True);_write(PLAN,p);return p


def run(core):
    seal();deck=t.seal();f=t.source('carried')
    d=_read(f)['rows'];n=[r for v in d for r in v['new']['outcome']];b=[r for v in d for r in v['new']['body']]
    m=comp.Compatible(n,b)
    x=_read(OUT) if OUT.exists() else dict(protocol=_hash(PLAN),rows=[])
    if x['protocol']!=_hash(PLAN) or [r['id'] for r in x['rows']]!=[q['id'] for q in deck['assessment'][:len(x['rows'])]]:
        raise ValueError('Not the frozen same physical experience continuation')
    s.t.world_init([core],Value('i',0));w=s.t.WORLD
    for c in deck['assessment'][len(x['rows']):]:
        r,_=s.actual_game(w,c,deck['shots'][str(c['id'])],m,False)
        r['new']=dict(outcome=[],body=[],actual_signed_probes=[])
        x['rows'].append(r);_write(OUT,x)
        print('TT435 no archive, same new data',c['index']+1,c['id'],r['own'],r['far'],flush=True)
    y=_read(t.ROOT/'pooled.json.gz')['rows']
    z=dict(protocol=_hash(PLAN),same_new_pairs=len(n),same_body=len(b),tape_sha256=_hash(OUT),
           no_archive_stats=grade.contacts(x['rows']),archive_plus_identical_new=grade.contacts(y),
           archive_effect_when_new_identical=grade.pair(x['rows'],y))
    _write(ROOT/'results.json',z)
    return z


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('--core',type=int,default=1);q=a.parse_args()
    run(q.core)
