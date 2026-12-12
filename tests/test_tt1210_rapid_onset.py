from pathlib import Path

import numpy as np

from scripts.experimental import tt1210_rapid_onset as R
from scripts.experimental.tt4_transfer_trial import _hash, _read
from scripts.experimental.tt19_view_full_game import digest_json


def test_native_onset_comparison():
    plan = _read(R.PLAN)
    assert all(_hash(Path(f))==h for f,h in plan['pins'].items())
    stats = _read(R.ROOT/'summary.json')
    assert stats['protocol']==_hash(R.PLAN) and not stats['advance']
    assert len(plan['rows'])==45 and len(stats['files'])==12
    for i,(r,legal) in enumerate(zip(plan['rows'],stats['records'],strict=True)):
        pt = _read(Path(r['path']))['points'][r['j']]
        assert r['k']>0
        assert all(r[k]==v for k,v in R.describe(pt,r['k']).items())
        if min(r['offsets'])==0:
            assert legal==[r['paid']]*4
            continue
        f = R.path(i)
        assert _hash(f)==stats['files'][f.name]
        z = _read(f)
        assert z['protocol']==stats['protocol'] and z['row']==i
        result = {q['offset']:q for q in z['results']}
        assert legal==[result[j]['legal'] for j in r['offsets']]
        assert result[0]['legal']==r['paid']
        assert result[0]['contact']==r['contact'] and result[0]['exit']==r['exit']
        for dose,h in zip(R.LEVEL[1:],r['offsets'][1:],strict=True):
            start = min(r['offsets'])
            prefix = result[h]['observed'][:1+h-start]
            assert not any(R.trigger(v['x'],dose) for v in prefix[:-1])
            assert R.trigger(prefix[-1]['x'],dose)
    for s in stats['results']:
        y = np.array([v for r,v in zip(plan['rows'],stats['records'],strict=True)
                      if r['panel']==s['panel']])
        assert s['legal']==y.sum(0).tolist()
        assert s['gains']==(y&~y[:,:1]).sum(0).tolist()
        assert s['losses']==(~y&y[:,:1]).sum(0).tolist()
    assert stats['results'][0]['legal']==[7,8,8,8]
    assert stats['results'][1]['legal']==[14]*4


def test_reconstruct_public_commands():
    model = R.T.motor('prior')
    for i,r in enumerate(_read(R.PLAN)['rows']):
        if min(r['offsets'])==0:
            continue
        g = _read(Path(r['path']))
        pt = g['points'][r['j']]
        w = pt['windows'][r['k']]
        mem = R.T.Memory('carry',g['start'])
        for earlier in g['points'][:r['j']]:
            for c in earlier['credit']:
                mem.update(c['eligibility'],c['legal'])
        for c in pt['credit'][:r['k']]:
            mem.update(c['eligibility'],c['legal'])
        assert digest_json(mem.state())==w['memory']
        for trial in _read(R.path(i))['results']:
            start = min(r['offsets'])
            lead = trial['offset']
            model.pre = w['pre'][:len(w['pre'])+lead]
            move = R.T.Select(model,mem)
            prev = np.array(model.pre[-1]['q'])
            tape = trial['tape']
            assert tape[:lead-start]==pt['actions'][w['t']+start:w['t']+lead]
            for j,p in enumerate(trial['observed'][lead-start:]):
                idx = j+lead-start
                x = None if p['x'] is None else np.array(p['x'])
                if x is not None and x[4]>.85:
                    assert not np.any(tape[idx:])
                    break
                q = np.array(p['q'])
                u = move.step(j,x,q,prev,np.array(p['ref']),model.limits)
                np.testing.assert_array_equal(tape[idx],u)
                prev = q
