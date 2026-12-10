"""Check whether the changed movement lookup really altered issued joint rates."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt548_aim_height as study
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json


def replay(path, point):
    court=study.court
    a, (cam, rig, stride,lo,hi)=court.M.WORLD[0]
    card=point['card']; a.launch(point['shot'],card=card); a.partner.reset(seed=card['seed'])
    sense=court.V.Interleaved(rig,a.control_dt,False)
    ref=np.asarray(_read(court.C.NEAR.source.PLAN)['ready']).copy()
    live=study.Aim(study.Credit(),None,0)
    shadow=study.DIRECT('phased')
    starts={w['t']:w['choice'] for w in point['windows']}
    effect={i:[] for i in range(3)}
    with patch.object(court.M.C.core,'draw',court.C.plan.DRAW),court.C.NEAR.local.partner.enabled([]):
        for t,issued in enumerate(point['actions']):
            q=a.joints.copy()
            x=sense.step(t,cam,q)[0]
            if t in starts:live.frozen=starts[t]
            actual=live.command(x,q,ref,stride,lo,hi)
            unchanged=shadow.command(x,q,ref,stride,lo,hi)
            if not np.array_equal(actual,issued):
                raise ValueError('Shifted actor did not reproduce the real signed command')
            if live.choice is not None and x is not None and x[4]<-.90:
                effect[live.choice].append(float(np.max(abs(actual-unchanged))))
            _,_,done,cap,_=a.exchange(issued,court.MP.FAR_COMMAND)
            if (done or cap)!=(t+1==len(point['actions'])):raise ValueError('Physical length changed')
            ref=np.clip(ref+stride*actual,lo,hi)
    if (digest_json(a.events)!=digest_json(point['events']) or
        digest_json(a.point_placements())!=digest_json(point['placements'])):
        raise ValueError('Changed physical result')
    return dict(source=_hash(path),id=card['id'],controls=len(point['actions']),effect=effect)


def run(core):
    study.seal();study.court.C.worker([core])
    files=sorted(study.ROOT.glob('practice-??.json.gz'));examples=[];seen=set()
    for f in files:
        p=_read(f)['points'][0]
        if p['windows']:
            k=p['windows'][0]['choice']
            if k not in seen:
                examples.append(replay(f,p));seen.add(k)
        if len(seen)==3:break
    all_stats={}
    for k in range(3):
        delta=[v for r in examples for v in r['effect'][k]]
        all_stats[k]=dict(clocks=len(delta),changed_025=sum(v>.025 for v in delta),
                          median=None if not delta else float(np.median(delta)),
                          peak=None if not delta else max(delta))
    _write(study.ROOT/'signed-control-witness.json',dict(examples=examples,same_state_effect=all_stats))


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__); cli.add_argument('--core',type=int,default=3)
    run(cli.parse_args().core)
