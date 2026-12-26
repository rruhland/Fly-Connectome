import gzip
import json
import numpy as np

from scripts.continual import position_motor as fit, position_motor_score as score


def test_unit_phase_and_restoring_action():
    phase = fit.basis(np.array([-50.,-1.,0.,2.,100.]))
    np.testing.assert_allclose(phase.sum(1),1.)
    assert (phase>=0).all()
    u = np.array([10.,-10.,2.])
    v = np.zeros(3)
    for _ in range(8):
        w = fit.step(np.zeros(3),u,v,np.zeros(3),4)
        assert np.max(abs(w-v))<=4
        u,v = u+w,w
    assert abs(u).max()<=1


def test_no_future_reading_in_position_targets():
    w = json.loads((fit.ROOT/'fit.json').read_bytes())['learned']
    e = next(fit.dataset([],False))
    t = fit.issue(e,[w])
    e.pop('observations')
    e['tape'][e['cut']:,1:4] = 999.
    np.testing.assert_array_equal(t,fit.issue(e,[w]))


def test_scores_and_displacement_from_individual_contacts():
    q = json.loads(gzip.decompress((fit.ROOT/'results.json.gz').read_bytes()))
    assert fit.src.pins([fit.Path(k) for k in q['pins']])==q['pins']
    for name,group in q['stats'].items():
        rows = [r for r in q['rows'] if (r['panel'].startswith('CL') if name=='practice' else r['panel']==name)]
        for k,c in group.items():
            assert score.stats(rows,k)==c
            for r in rows:
                a = r['table'][k]
                assert int(np.cumprod([v>.05 and h>=.045 for v,h,*_ in a['contacts'][1:]]).sum())==a['hits'][0]


def test_matched_clock_rebuild_on_both_screens():
    from scripts.continual import position_clock as clock
    result = json.loads((fit.ROOT/'clock.json').read_bytes())
    w = np.array(json.loads((fit.ROOT/'fit.json').read_bytes())['learned']).reshape(-1,fit.N)
    records = [r for r in result['rows'] if r['panel'] in ('constant','both')]
    for e,r in zip(fit.dataset([],True),records,strict=True):
        u = clock.issue(e,w)
        np.testing.assert_array_equal(u[0],fit.issue(e,[w])[0,0])
        assert abs(u[1:]-u[0]).max()==r['learned']['gap']
        if e['cut']<e['stop']:
            a = np.diff(u[:,e['cut']-2:e['stop'],1:4],n=2,axis=1)
            assert np.all(abs(a)<=np.where(e['h'][None]+fit.OFFSETS[:,None]<=0,4,7)[:,:,None])
