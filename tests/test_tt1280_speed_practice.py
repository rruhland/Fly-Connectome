from pathlib import Path

import numpy as np

from scripts.experimental import tt1280_speed_practice as P, tt1281_pooled_drives as F
from scripts.experimental import tt1282_fast_consensus as M, tt1283_fast_repairs as L
from scripts.experimental import tt1284_onset_practice as A
from scripts.experimental.tt4_transfer_trial import _hash,_read


def checked(module):
    p = _read(module.PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    s = _read(module.ROOT/'summary.json')
    assert s['protocol']==_hash(module.PLAN)
    return s


def test_onsets_and_memory():
    s = checked(P)
    assert s['fixture']==_hash(P.DATA)
    with np.load(P.DATA) as f:
        assert len(f['state'])==len(f['received'])==44
    assert len({r['source'] for r in s['rows']})==43
    assert len({r['launch'] for r in s['rows']})==17
    for r in s['rows']:
        w,_,_ = M.initial(r)
        assert w['ticks'][6]['q']==r['q']
        assert w['ticks'][6]['ref']==r['ref']
        assert w['ticks'][6]['x']==r['x']
        assert P.eligible(w['ticks'][0]['x']) and r['k']>0
        assert P.R.digest_json(w['ticks'][:7])==r['source']


def test_population_and_policy_ablation():
    rows = _read(P.ROOT/'summary.json')['rows']
    p = checked(F)
    history = F.ROOT/'practice.json.gz'
    assert p['history']==_hash(history)
    for name,group in p['results'].items():
        h = _read(history)[name][-1]
        assert h['z'][h['winner']]==group['z']
        train = [r for r in group['rows'] if r['panel']==1189]
        prefixes = {rows[r['index']]['source'] for r in train}
        assert [r['legal'][2] for r in train]==[x[h['winner']] for x in h['y']]
        for r in group['rows']:
            src = rows[r['index']]
            assert name==F.group(src['onset'],src['x'])
            assert (src['source'] in prefixes)==r['repeat']
            assert r['legal'][0]==src['paid']
    scored = checked(M)
    y = np.array([r['legal'] for r in scored['records']])
    assert y[:,0].tolist()==[r['paid'] for r in rows]
    assert y.sum(0).tolist()==scored['stats']['legal']==[24,22,22,24]
    assert y.any(1).sum()==scored['stats']['upper']==26


def test_local_repair_comparison():
    later = checked(L)
    early = checked(A)
    assert _hash(A.DATA)==early['fixture']
    cases = [r for r in later['rows'] if not r['paid']]
    assert [r['index'] for r in cases]==[r['index'] for r in early['rows']]
    assert len(cases)==20
    for left,right in zip(cases,early['rows'],strict=True):
        assert left['legal']==right['later']
        assert left['robust']==right['later_robust']
        for module,row,k in ((L,left,'legal'),(A,right,'paid')):
            f = module.ROOT/f"case-{row['index']:02}.json.gz"
            assert _hash(f)==row['digest']
            data = _read(f)
            assert data['protocol']==_hash(module.PLAN)
            z = data['lesson']
            assert z['legal']==row[k] and z['repeats']==row['repeats']
            assert (row[k] and row['repeats']>=6)==row['robust']
            assert np.abs(z['rates']).max()<=.800001
