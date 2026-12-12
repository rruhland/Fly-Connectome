from copy import deepcopy
from pathlib import Path

from scripts.experimental import tt1205_blocked_feed as run, tt1206_arm_tempo as timing
from scripts.experimental.tt4_transfer_trial import _read, _hash


def test_prior_and_transfer_receipts():
    for project in (run.T.V.P.C, run.T.V.P, run.T.V, run.T, run):
        p = project.PLAN
        assert all(_hash(Path(f))==h for f,h in _read(p)['pins'].items())
        report = _read(p.parent/'summary.json')
        assert report['protocol']==_hash(p)
    for role in run.T.ROLES:
        witness = _read(run.R.ROOT/f'{role}.json')
        assert witness['checker']==_hash(Path(run.R.__file__))
        assert witness['protocol']==_hash(run.T.PLAN)
        assert witness['stats']['misses']==witness['stats']['supported']
        assert len(witness['stats']['blocked'])==int(role=='prior')
        for i,h in enumerate(_read(run.T.ROOT/f'{role}.json')['files']):
            assert h==_hash(run.T.ROOT/f'{role}-{i:02}.json.gz')


def test_clamp_cannot_cancel_late_or_touched_fault():
    game = _read(run.path(4))
    assert game['rulings']==['opponent_miss','blocked','arm_fault']
    assert [p['opening_count'] for p in game['points']]==[0,3,4]
    assert [p['closing_count'] for p in game['points']]==[3,4,8]
    p = game['points'][1]
    assert run.blocked(p)
    late = deepcopy(p)
    late['terminal']['time']+=.001
    assert not run.blocked(late)
    p['placements']['delivered'][-1]['near_contact']={'time':2.9}
    assert not run.blocked(p)


def test_continuity_and_arm_timing():
    state = _read(run.T.PLAN)['start']
    audit = _read(run.ROOT/'summary.json')
    assert audit['scores']==[3,3,4,2,8,3,1,2,2,1,1,1]
    assert audit['changes']==_read(run.T.ROOT/'summary.json')['changes']
    proofs = iter(audit['records'])
    for i,score in enumerate(audit['scores']):
        g = _read(run.path(i))
        assert g['start']==state
        mem = run.T.T.Memory('carry',state)
        count = 0
        for j,pt in enumerate(g['points']):
            rec = next(proofs)
            assert rec['digest']==_hash(run.path(i))
            ruling = run.adjudicate(pt,count)
            assert ruling==rec['ruling']==g['rulings'][j]
            assert (ruling=='arm_fault')==(j==len(g['points'])-1)
            for k,c in enumerate(pt['credit']):
                if ruling!='blocked' or k<len(pt['credit'])-1:
                    mem.update(c['eligibility'],c['legal'])
            count = pt['closing_count']
        assert count==score and g['end']==mem.state()
        state = g['end']
    assert next(proofs,None) is None
    data = _read(timing.ROOT/'summary.json')
    assert data['protocol']==_hash(timing.PLAN)
    assert _hash(Path(timing.__file__))==_read(timing.PLAN)['code']
    for label,files in _read(timing.PLAN)['cohorts'].items():
        rows = []
        for f,h in files.items():
            assert _hash(Path(f))==h
            rows.extend(timing.rows(_read(Path(f))))
        assert rows==data['results'][label]['records']
    assert data['results']['1189']['stats']['over_at_near_bounce']==18
