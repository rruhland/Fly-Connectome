"""Repeat and extend TT571 online play with an isolated public referee score channel."""
from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt571_online as original
from .tt4_transfer_trial import _read, _write, _hash

ROOT=original.ROOT
PLAN=ROOT/'public-online-protocol.json'
RESULT=ROOT/'public-online-results.json'


def file(role,i):return ROOT/f'public-online-{role}-{i:02}.json.gz'


def records(ledger):
    """Receive ordinary award times, an official terminal reason and optical actions only."""
    b=list(ledger['times']);bits=[1.]*len(b)
    if ledger['reason']=='arm_fault':
        b.append(float(ledger['ended']));bits.append(0.)
    feedback=[];ambiguous=0;start=-1.e-6
    for i,end in enumerate(b):
        prev=[w for w in ledger['windows'] if start<w['t']/60.<=end+1.e-9]
        if len(prev)==1:
            a=prev[0]
            # In this same physical point any later own legal award or genuine
            # arm fault after a paid award implies a subsequent offered ball.
            # An opponent miss/winner appends nothing; next service is not used.
            following=bits[i+1] if bits[i]==1. and i+1<len(bits) else None
            departure=a['departure']
            feedback.append(dict(t=a['t'],mode=a['mode'],feature=a['feature'],explore=a['explore'],
                legal=bits[i],powered=following is not None,following=following,
                target=bits[i]+(original.C.REV*following if following is not None else 0.),
                measured_departure=None if len(departure)<2 else np.median(departure,axis=0).tolist()))
        elif len(prev)>1:ambiguous+=len(prev)
        start=end
    return feedback,ambiguous


def settle(point):
    # Production allowlist. Neither the native event list nor placements
    # can enter records(), even as optional input.
    return records(dict(times=point['counted_times'],reason=point['reason'],
                        ended=point['terminal']['time'],windows=point['windows']))


@contextmanager
def public_execution():
    with patch.multiple(original,PLAN=PLAN,RESULT=RESULT,file=file,settle=settle):
        yield


def seal():
    inherited=original.check()
    n={r:sorted(p.name for p in ROOT.glob(f'online-{r}-*.json.gz'))for r in original.ROLES}
    provenance=dict(initial_protocol=str(original.PLAN),initial_sha256=_hash(original.PLAN),
          partial_native_reader_trials=n,initial_used_for_training=False,
          reason='The first two workers used a broader native-event-container reader. '
                 'Stopped after commissioning. Re-execute every assigned role from the same '
                 'initial predictor, public lottery and chronological release order with a strict public '
                 'score allowlist. The retained legacy files never initialize new live weights.')
    q=dict(inherited,schema='tt571-strict-public-point-boundary-carried-online',
           pins={**inherited['pins'],str(Path(__file__)): _hash(Path(__file__)),str(original.PLAN):_hash(original.PLAN)},
           feedback='Point-boundary learning from only ordinary legal award times, official playable fault '
                    'terminal, and own optical action windows. Current legal winner earns one. '
                    'Infer a later offered receipt only from another legal own award or genuine terminal '
                    'arm fault in the same point; never infer across service. No event containers, native '
                    'contact, native bounce, native placement, opponent intent or future in the update.',
           provenance=provenance)
    if PLAN.exists():
        if _read(PLAN)!=q:raise ValueError('Public-only acquisition identity is no longer the original sealed one')
    else:_write(PLAN,q)
    with public_execution():original.check()


def equivalence():
    """Read-only comparison of saved commissioning outcomes, never a policy label input."""
    audits={};differences=[]
    for role in original.ROLES:
        a=[]
        for initial in sorted(ROOT.glob(f'online-{role}-*.json.gz')):
            x=_read(initial);other=file(role,x['index'])
            if not other.exists():continue
            y=_read(other)
            if not x['complete'] or not y['complete']:continue
            fields=[k for k in ('start','current','returns','selected') if k in x]
            exact=all(x[k]==y[k] for k in fields) and len(x['points'])==len(y['points']) and all(
                v[k]==w[k] for v,w in zip(x['points'],y['points'],strict=True)
                for k in ('actions','events','placements','score_feedback','ambiguous'))
            z=dict(id=x['index'],exact=bool(exact),legacy_sha256=_hash(initial),public_sha256=_hash(other))
            a.append(z)
            if not exact:differences.append(dict(role=role,**z))
        audits[role]=a
    _write(ROOT/'public-commissioning-equivalence.json',dict(protocol=_hash(PLAN),rows=audits,differences=differences))
    print('TT571 public commissioning exact reissues',sum(q['exact']for a in audits.values()for q in a),
          'differences',len(differences),flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('task',choices=('seal','play','report','equivalence'))
    p.add_argument('--role',choices=original.ROLES,default='carried');p.add_argument('--core',type=int,default=3);a=p.parse_args()
    if a.task=='seal':seal()
    elif a.task=='equivalence':equivalence()
    else:
        with public_execution():
            if a.task=='play':original.play(a.role,a.core)
            else:original.report()
