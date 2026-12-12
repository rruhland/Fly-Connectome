from pathlib import Path

import numpy as np

from scripts.experimental import tt1212_native_pitch as P
from scripts.experimental.tt4_transfer_trial import _hash, _read

M,R = P.M,P.R


def test_teacher_examples_and_public_cutoffs():
    for plan in (M.PLAN,P.L.PLAN,P.PLAN):
        assert all(_hash(Path(f))==d for f,d in _read(plan)['pins'].items())
    summary = _read(M.ROOT/'summary.json')
    assert summary['protocol']==_hash(P.L.PLAN) and summary['readout']==_hash(M.POLICY)
    lessons = summary['lessons']
    assert len(lessons)==summary['n']==111
    assert not {r['launch'] for r in lessons}&{r['launch'] for r in _read(R.PLAN)['rows']}
    fast = [r for r in lessons if r['observed']>=2.8]
    assert len(fast)==summary['powered']==98
    policy = _read(M.POLICY)
    assert policy['speed']==np.quantile([r['pred'] for r in fast],.25)
    assert policy['tilt']==np.median([r['tilt'] for r in fast])


def test_reconstruct_signed_pitch_doses():
    report = _read(P.ROOT/'summary.json')
    assert report['protocol']==_hash(P.PLAN)
    rows = _read(R.PLAN)['rows']
    model = P.T.motor('prior')
    model.pitch = _read(M.POLICY)
    for i,(r,awards) in enumerate(zip(rows,report['records'],strict=True)):
        if not r['offsets'][2]:
            assert awards==[r['paid']]*4
            continue
        f = P.path(i)
        assert _hash(f)==report['files'][f.name]
        case = _read(f)
        assert case['protocol']==report['protocol'] and case['row']==i
        g = _read(Path(r['path']))
        mem = P.T.Memory('carry',g['start'])
        for old in g['points'][:r['j']]:
            for c in old['credit']:
                mem.update(c['eligibility'],c['legal'])
        pt = g['points'][r['j']]
        for c in pt['credit'][:r['k']]:
            mem.update(c['eligibility'],c['legal'])
        w = pt['windows'][r['k']]
        if case['change'] is None:
            model.dose = 1.
            move,prev = P.start(model,w,pt,mem)
            h = w['ticks'][8]
            move.step(8,h['x'],np.array(h['q']),prev,np.array(h['ref']),model.limits)
            assert move.change is None and awards==[r['paid']]*4
            continue
        assert np.max(np.abs(case['change']))<=.650000001
        assert i in report['active']
        assert [trial['legal'] for trial in case['results']]==awards
        base = case['results'][0]
        assert awards[0]==r['paid'] and base['contact']==r['contact']
        assert base['exit'][1]==r['exit']
        for dose,trial in zip(P.DOSES,case['results'],strict=True):
            model.dose = dose
            move,prev = P.start(model,w,pt,mem)
            assert trial['dose']==dose and trial['observed'][0]==w['ticks'][8]
            for j,p in enumerate(trial['observed']):
                x = None if p['x'] is None else np.array(p['x'])
                if x is not None and x[4]>.85:
                    assert not np.any(trial['tape'][j:])
                    break
                q = np.array(p['q'])
                u = move.step(j+8,x,q,prev,np.array(p['ref']),model.limits)
                np.testing.assert_array_equal(u,trial['tape'][j])
                prev = q
            np.testing.assert_allclose(move.change,case['change'],atol=1e-12)
    for group in report['reports']:
        y = np.array([a for a,r in zip(report['records'],rows) if r['panel']==group['panel']])
        assert y.sum(0).tolist()==group['legal']
        assert (y&~y[:,:1]).sum(0).tolist()==group['gains']
        assert (~y&y[:,:1]).sum(0).tolist()==group['losses']
