from pathlib import Path
from statistics import median
import numpy as np

from scripts.experimental import tt858_feedback_exchange as F, tt860_slow_recall as D
from scripts.experimental import tt861_dual_retention as R
from scripts.experimental.tt4_transfer_trial import _read,_hash

U = R.U


def test_compensated_feedback_trials():
    s = _read(F.ROOT/'summary.json')
    assert s['repair']==_hash(F.ROOT/'resume.json')
    fix = _read(F.ROOT/'resume.json')
    assert fix['protocol']==s['protocol']==_hash(F.PLAN)
    assert _hash(Path(fix['source']))==fix['digest']
    f = F.ROOT/'rows.json.gz'
    rows = _read(f)
    assert len(rows)==13 and _hash(f)==s['rows']
    assert [r['base']['active'] for r in rows].count(6)==1
    for key in F.MODES:
        a = np.array([[v['legal'] for v in r['results'][key]] for r in rows],int)
        stats = s['results'][key]
        assert not stats['common'] and not a[:12].all(0).any()
        assert stats['spoils']==(10-a[2:12].sum(0)).tolist()
        assert stats['held']==a[12].tolist()
        assert stats['cross']==[a[0,3:].sum(),a[1,:3].sum()]
        assert all(v['replayed'] for r in rows for v in r['results'][key])


def test_movement_competence_evidence():
    s = _read(U.ROOT/'summary.json')
    p = _read(U.PLAN)
    assert s['protocol']==_hash(U.PLAN) and s['advance'] and s['skill']
    assert p['counts']==[30,57,68]
    for role,r in s['results'].items():
        assert r['first']==sum(r['scores'][:9]) and r['total']==sum(r['scores'])
        last = U.ROOT/f'{role}-17.json.gz'
        z = _read(last)
        assert _hash(last)==r['files'][-1]
        assert z['end']['n']==r['end']
        n = 0 if role=='cold' else len(p['lessons'])
        if role in ('cold','carry'):
            n += r['left']
        assert len(z['end']['lessons'])==n
    assert [s['results'][k]['total'] for k in U.ROLES]==[81,110,102,68]


def test_broad_slow_archive():
    s = _read(D.ROOT/'summary.json')
    assert not s['advance'] and not s['changed'] and not s['lost']
    c = _read(D.ROOT/'controls.json')
    assert sum(v[0] for v in c['counts'])==142 and len(c['rows'])==45
    assert s['controls']==_hash(D.ROOT/'controls.json')
    for r in s['rows']:
        f = D.path(r)
        assert _hash(f)==r['file']
        for k,v in _read(f)['results'].items():
            assert D.digest_json(v['tape'])==v['replay']['commands']
            assert r[k]==v['replay']['legal']
    assert s['wins']=={'base':3,'early':4,'all':5}


def test_retention_ledger():
    s = _read(R.ROOT/'summary.json')
    prev = _read(R.X.ROOT/'summary.json')['results']['trio']
    assert s['protocol']==_hash(R.PLAN) and s['retained']
    assert s['live']==[3] and median(s['scores'])==26.5
    assert sum(s['answers'])==1433 and s['scores'].count(0)==3
    state = _read(R.LAST)['end']
    for i,h in enumerate(s['files']):
        f = R.ROOT/f'game-{i:02}.json.gz'
        assert _hash(f)==h
        z = _read(f)
        assert state==z['start']
        state = z['end']
        g = z['physical']
        assert bool(g)==(i in s['live'])
        assert s['scores'][i]==(g['returns'] if g else prev['scores'][i])
    assert state['n']==[148,4686] and len(state['lessons'])==164


def test_outcome_specific_controls_and_sensitivity():
    from scripts.experimental import tt862_skill_controls as C
    s = _read(C.ROOT/'summary.json')
    prior = _read(U.ROOT/'summary.json')['results']
    assert s['protocol']==_hash(C.PLAN) and s['benefit'] and s['robust']
    for k,v in {**prior,**s['results']}.items():
        if k=='carry':
            continue
        d = np.subtract(prior['carry']['scores'],v['scores'])
        assert d.sum()==s['paired'][k]['net']
        assert d.sum()-d.max()==s['paired'][k]['minimum']>0
    for k in ('wins','mistakes'):
        z = _read(C.ROOT/f'{k}-17.json.gz')
        assert set(v[-1] for v in z['end']['lessons'])=={int(k=='wins')}


def test_preassigned_lesson_transfer():
    from scripts.experimental import tt863_lesson_transfer as H
    s = _read(H.ROOT/'summary.json')
    assert s['protocol']==_hash(H.PLAN) and not s['advance']
    f = H.ROOT/'rows.json.gz'
    assert s['rows']==_hash(f)
    rows = _read(f)
    assert len(rows)==16 and sum(r['base']['legal'] for r in rows)==13
    for r in rows:
        assert r['legal'][3]==r['legal'][1+int(r['low'])]
        assert r['legal'][5]==r['base']['legal']
    assert s['lost'][3]==6 and not any(s['won'])
