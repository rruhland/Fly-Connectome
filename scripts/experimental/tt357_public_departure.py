"""Reconstruct actual public stereo for TT355 centered and adapted responses."""
from argparse import ArgumentParser
from contextlib import closing
from pathlib import Path

import numpy as np

from . import tt302_original_stereo_replay as stereo, tt355_centered_departure as close
from .tt19_view_full_game import digest_json
from .tt29_endurance import audit
from .tt4_transfer_trial import _hash,_read,_write

ROOT=Path('artifacts/tt357_public_departure')
CONTROL=ROOT/'camera-protocol.json'
CASE=10871


def source(i):
    p=_read(close.PLAN);prior=_read(close.base.PLAN)
    case=next(c for c in prior['cases'] if c['id']==i)
    data=close.base.old.held_stream(case)
    f=close.ROOT/'actual'/f'{i}.json';r=_read(f)
    if not r['same_native_prefix'] or r['protocol_sha256']!=_hash(close.PLAN):raise ValueError('Unverified real practice prefix')
    return case,data,f,r


def seal():
    c,data,f,r=source(CASE)
    p=dict(id=CASE,leg=c['leg'],pins={str(f):_hash(f) for f in (f,close.PLAN,close.TARGETS,close.RESULT,
                                                               stereo.OPTIC,Path(stereo.__file__),Path(__file__),data['f'])},
           capture='Independent ordinary actor-selected stock images, with no changes to the recorded physical controls. '
                   'Reconstruct every actual optical exposure in order from original launch. Compare available TT340 '
                   'public observations and actual joint states through unchanged pre-intervention controls, then '
                   'consume only the newly reconstructed public selected frames, parsed in causal photo order.',
           label='Require supported public deflection using the unchanged TT302 optical continuity readout. Native events '
                 'verify tape parity and may grade after the estimate, not select or timestamp the label. No simulation '
                 'velocity or earlier native results provide a training target.')
    ROOT.mkdir(exist_ok=True,parents=True)
    if CONTROL.exists() and _read(CONTROL)!=p:raise ValueError('TT357 image replay source changed')
    if not CONTROL.exists():_write(CONTROL,p)
    return p


def inspect(case,data,actual):
    k=actual['start_tick']
    actions=data['u'][:k].tolist()+actual['actions_after_shared_prefix']
    ledger=actual['events'];row=dict(shot=data['row']['shot'],actions=actions,events=ledger,
                          placements=actual['placements'],score=audit(ledger,opening_side=1),
                          searches=[g for g in data['row']['searches'] if g['tick']<k])
    game=close.base.old.inverse.common.old
    with (stereo.enabled(),stereo.fast_bounce.enabled(),game.driver.enabled(),game.centered(data['doc']['ready']),
          closing(close.base.old.inverse.common.OP.arena()) as a):
        cam,rig,stride,lo,hi=stereo.stock.resources(a)
        with closing(cam):new=stereo.expose(a,cam,rig,stride,lo,hi,data['doc']['ready'],case['card'],row)
    x0=data['x'][:k]
    x1=np.array([s[1] if s[1] is not None else [np.nan]*6 for s in new['public_estimate'][:k]])
    q0=data['q'][:k];q1=np.asarray([s[1:7] for s in new['encoder_blade'][:k]])
    raw=stereo.classify(new)
    before=data['score_messages']
    official=[t for side,t in before if side==-1]
    trial=[r for r in raw if k-18<=r['gate'] and r['gate']*close.DT<official[case['leg']]+.55]
    opt=next((row['observer'] for row in trial if row['observer']['kind']=='observed_deflection'),None)
    both=np.isfinite(x0).all(axis=1)&np.isfinite(x1).all(axis=1)
    q_same=np.all(q0==q1,axis=1)
    parity=dict(expected_prefix_clocks=k,raw_native_events_equal=new['same_events_placements_score'],
                q_exact=int(q_same.sum()),both_available=int(both.sum()),
                optical_availability_match=int((np.isfinite(x0).all(axis=1)==np.isfinite(x1).all(axis=1)).sum()),
                exact_optical_vectors=int(np.all(x0[both]==x1[both],axis=1).sum()),
                max_saved_optical_abs_gap=float(np.max(abs(x0[both]-x1[both]))) if both.any() else None)
    if not q_same.all():raise ValueError('Changed actual encoder base')
    return dict(source_native_action_sha256=digest_json(actions),k=k,case=case['id'],leg=case['leg'],
                no_native_inputs_to_departure=True,original_prefix_parity=parity,raw_camera_tape=new,
                public_observers=trial,public_departure=opt,
                public_score_messages=[[e['side'],e['time']] for e in ledger if e['kind']=='legal_return'])


def capture():
    p=seal();c,data,original,proof=source(CASE)
    out=ROOT/'centered-camera.json.gz'
    if out.exists():
        d=_read(out)
        if d['protocol_sha256']!=_hash(CONTROL) or d['source_sha256']!=_hash(original):raise ValueError('Acquisition changed')
    else:
        d=inspect(c,data,proof['actual']);d.update(source_sha256=_hash(original),protocol_sha256=_hash(CONTROL))
        _write(out,d)
    print('TT357 image lead',d['original_prefix_parity'],d['public_departure'],flush=True)
    return d


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('stage',choices=('seal','capture'))
    {'seal':seal,'capture':capture}[cli.parse_args().stage]()
