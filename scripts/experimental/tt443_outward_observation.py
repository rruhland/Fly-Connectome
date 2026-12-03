"""Restore the actual matched stroke and remeasure one optical crossing, without new outcomes."""
from argparse import ArgumentParser
from copy import deepcopy
from multiprocessing import Value
from pathlib import Path
from unittest.mock import patch
import math

import numpy as np

from . import tt443_continuation_value as t, tt402_exit_learning as rgb
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

ROOT=t.ROOT/'raw-calibration'
PLAN=ROOT/'measurement-plan.json'
RAW=ROOT/'actual-outward.json.gz'
MODEL=ROOT/'value.json'


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(k))!=v for k,v in p['pins'].items()):raise ValueError('Original physical acquisition or optical calibration changed')
        return p
    p=t.seal();d=_read(t.ACQ)
    if len(d['rows'])!=len(p['source_windows']):raise ValueError('Wait for all original physical reply variations')
    if _read(t.MODEL)['advance']:raise ValueError('Original calibration already qualifies. Do not add another')
    if any(t.ROOT.glob('held-*.json.gz')):raise ValueError('This optical repair is sealed before any held games')
    pins=(Path(__file__),Path(rgb.__file__),Path(t.optics.__file__),Path(t.__file__),t.PLAN,t.ACQ,t.MODEL)
    p=dict(pins={str(f):_hash(f) for f in pins},same_direct_value=True,
        decision='The inbound-oriented causal tracker left several paid optical departures unmeasured. Reobserve only the first archived new seed for each of the same '
                 '22 state/action choices, using their actually issued physical commands up to the publicly visible outward flight. '
                 'Use the verified original raw stereo centroid detector and one fixed y=-0.65 m crossing (x,z), with no native geometry feature. '
                 'All previously realized legal and follow-through rewards remain exact. No new branch decisions or later reply rollouts. '
                 'Keep the original model and same release-excluded and held gate, run only if the repaired measurement supports useful choices.')
    ROOT.mkdir(exist_ok=True,parents=True);_write(PLAN,p);return p


def reobserve(w,f,original):
    a,res=w[:2];cam,rig,stride,lo,hi=res;eye,p,actor=f.restore(a,rig);q0=p['q'];ref=p['ref'].copy();s=original['current']['separation']
    last=int(math.ceil((s['time']+.53)/t.DT));raw=[]
    for n,v in enumerate(original['sensors']):
        j=v['tick'];q=a.joints.copy()
        if j>last:break
        if q.tolist()!=v['q'] or not np.allclose(ref,v['ref'],atol=2e-13,rtol=0.):raise ValueError('Raw-centroid reissue changed achieved encoder or reference')
        if j%2==0 and n:
            images=cam.capture();_ = t.MP.observed(eye,j,images,q);raw.append([j,rgb.readball(images,rig)])
        elif n:t.MP.observed(eye,j,None,q)
        u=np.array(v['u']);z=a.exchange(u,t.MP.FAR_COMMAND);ref=np.clip(ref+u*stride,lo,hi)
        if z[2] or z[3]:break
    if digest_json(a.events)!=digest_json(original['events'][:len(a.events)]) or digest_json(s) not in {digest_json(e) for e in a.events}:
        raise ValueError('Raw camera reissue drifted from the fixed real departure')
    summary=t.optics.describe(raw,p['tick'],planes=(-.65,))
    c=summary['crossings'][0];feature=None if c is None else [c[1]/.20,(c[2]-1.20)/.25]
    return dict(descriptor=feature,public_optics=summary,captured=raw,original_native_separation=digest_json(s),events_prefix=digest_json(a.events))


def recover(w):
    p=seal();d=_read(t.ACQ);docs=_read(t.source.ACQ)['rows'];a=_read(t.source.PLAN);deck=a['decks']['practice']
    memo=_read(RAW) if RAW.exists() else dict(protocol=_hash(PLAN),rows=[]);src=d['rows']
    if memo['protocol']!=_hash(PLAN) or [x['subject'] for x in memo['rows']]!=[r['subject'] for r in src[:len(memo['rows'])]]:
        raise ValueError('Changed original re-observed physical cases')
    slot=None
    with patch.object(t.C.core,'draw',t.draw):
        for r in src[len(memo['rows']):]:
            q=r['subject']; j=q['slot']
            if slot!=j:
                c=deck['assessment'][j];t.CASE=None
                rr,v=t.source.full(w,a,c,deck['shots'][str(c['id'])],capture=True)
                if digest_json(rr['controls'])!=digest_json(docs[j]['baseline']['controls']):raise ValueError('Held archive reenactment did not recover exact original camera/control prefix')
                positions={x['tick']:x['fork'] for x in v};slot=j
            trial=r['paired_replies'][0];t.CASE=(q['leg'],trial['seed']);f=positions[q['tick']]
            summary={k:reobserve(w,f,trial[k]) for k in ('zero','alternate')}
            memo['rows'].append(dict(subject=q,unchanged_reply_seed=trial['seed'],measured=summary));_write(RAW,memo)
            print('TT443 raw redo',q['id'],q['leg'],[x['descriptor'] for x in summary.values()],flush=True)
    t.CASE=None
    return memo


def train_and_play(w,memo):
    p=t.seal();d=deepcopy(_read(t.ACQ));rows=d['rows'];changed=[]
    for r,s in zip(rows,memo['rows'],strict=True):
        if r['subject']!=s['subject']:raise ValueError('Optical and physical identities differ')
        observed=all(r['paired_replies'][0][k]['descriptor'] is not None for k in ('zero','alternate'))
        for g in r['paired_replies']:
            for k in ('zero','alternate'):g[k]['descriptor']=s['measured'][k]['descriptor']
        changed.append(dict(id=r['subject']['id'],leg=r['subject']['leg'],two_previously_detected=observed,
                            raw_single_plane=all(v['descriptor'] is not None for v in s['measured'].values())))
    with patch.object(t,'ROOT',ROOT),patch.object(t,'MODEL',MODEL):
        z=t.fit(p,d);_write(ROOT/'measurement-fit.json',dict(base_measurement=_hash(t.ACQ),raw=_hash(RAW),changed=changed,value=_hash(MODEL)))
        if z['advance']:t.held(w,p,z)
        t.report(p,d,z)


if __name__=='__main__':
    q=ArgumentParser(description=__doc__);q.add_argument('--core',type=int,default=0);mode=q.parse_args();seal();t.T.world_init([mode.core],Value('i',0));w=t.T.WORLD
    memo=recover(w);train_and_play(w,memo)
