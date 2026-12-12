from pathlib import Path
import numpy as np

from scripts.experimental import tt1252_pressure_audit as audit, tt1246_joint_transfer as trial
from scripts.experimental.tt4_transfer_trial import _hash,_read


def test_teacher_and_held_launch_policy():
    for study in (trial.C,trial):
        assert all(_hash(Path(f))==h for f,h in _read(study.PLAN)['pins'].items())
        assert _read(study.ROOT/'summary.json')['protocol']==_hash(study.PLAN)
    s = _read(trial.C.ROOT/'summary.json')['rows']
    assert [sum(r[k] for r in s) for k in ('before','after')]==[7,13]
    samples = []
    for i,r in enumerate(s):
        f = trial.C.ROOT/f'case-{i:02}.json.gz'
        assert _hash(f)==r['digest']
        z = _read(f)
        assert r['after']==z['replay']['legal']
        assert z['replay']['commands']==trial.R.digest_json(z['tape'])
        samples.append(z)
    lessons = list(map(trial.lesson,samples))
    report = _read(trial.ROOT/'summary.json')
    assert report['counts']==np.sum([r['outcomes'] for r in report['rows']],axis=0).tolist()
    for r,z in zip(report['rows'],samples,strict=True):
        q = trial.readout(lessons,r['launch'],z['history'][14]['x'])
        assert q==r['choice']
        assert all(lessons[j]['launch']!=r['launch'] for j in q['neighbors'])
        if not any(q['bias']):
            assert r['outcomes']==[z['case']['paid']]*3
            continue
        f = trial.ROOT/f"case-{r['i']:02}.json.gz"
        assert _hash(f)==r['digest']
        data = _read(f)
        assert data['protocol']==report['protocol'] and data['choice']==q
        for b,y in zip(data['branches'],r['outcomes'],strict=True):
            assert b['replay']['legal']==y and b['packets'][0]==z['history'][14]
            assert trial.R.digest_json(b['tape'])==b['replay']['commands']
            assert np.abs(b['tape']).max()<=.8
        for b in data['branches'][1:]:
            expected = np.clip(np.array(data['branches'][0]['tape'][0])+b['sign']*np.array(q['bias']),-.8,.8)
            assert expected.tolist()==b['tape'][0]


def test_mixed_partner_replay():
    study = audit.pilot
    p = _read(study.PLAN)
    s = _read(study.ROOT/'summary.json')
    proof = _read(study.ROOT/'switch.json')
    assert s['protocol']==proof['protocol']==_hash(study.PLAN)
    assert proof['steps']==5122 and proof['contacts']==96
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    state = p['start']
    games = []
    for i,h in enumerate(_read(study.ROOT/'prior.json')['files']):
        f = study.ROOT/f'prior-{i:02}.json.gz'
        assert _hash(f)==h
        g = _read(f)
        study.S.check_game(g)
        assert g['complete'] and g['start']==state and g['protocol']==s['protocol']
        assert study.N.G.S.match.verify_stream(g,p['deck'],i)==g['returns']
        assert study.N.opening(g)==study.N.opening(_read(study.N.L.ROOT/f.name))
        games.append(g)
        state = g['end']
    assert s['stats']['scores']==[g['returns'] for g in games]
    assert s['switches']==audit.census.change.summarize(audit.census.change.records(games))
    assert s['switches']['multiple']==[10,21]


def test_observed_extremes():
    s = _read(audit.ROOT/'summary.json')
    assert all(_hash(Path(f))==h for f,h in s['pins'].items())
    f = audit.ROOT/'replies.json.gz'
    assert _hash(f)==s['receipts']
    rows = _read(f)
    assert len(rows)==s['delivery']['legal_arm_returns']==36
    assert not s['delivery']['blocked']
    assert all(r['touch'] for r in rows)
    assert audit.census.sector_report(rows)==s['panel']['sectors']
    for key,n,k in [('high_125',5,4),('outer_left',3,3),('outer_right',9,7)]:
        sector = s['panel']['sectors'][key]
        assert (sector['touches_in_sector'],sector['legal_touches_in_sector'])==(n,k)
    short = [r for r in rows if r['timing']['near_pickup']<.15]
    assert len(short)==4 and not any(r['paid'] for r in short)
