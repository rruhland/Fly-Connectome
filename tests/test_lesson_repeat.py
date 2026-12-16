import numpy as np
from scripts.continual import lesson_repeat_trials as job,lesson_repeat_score as score


def test_readout_and_paired_donor():
    message = dict(z=[0.,.3,.4,.5,.6,.2,.3,-.5,.6,-.9],error=[-.5,.4,.1],angle=.1)
    other = dict(message,z=[0.]*10)
    d = job.updates(message,other)
    np.testing.assert_array_equal(d['wrist'],d['largest'])
    np.testing.assert_array_equal(d['wrist'],job.job.change(message,'wrist')[0])
    np.testing.assert_array_equal(d['reverse'],-d['wrist'])
    np.testing.assert_array_equal(d['direction'],d['minus'])
    assert not d['yoked'].any()
    z = job.updates(dict(message,z=[-1.2]+[0.]*9),other)
    assert z['largest'][0]==-1.2 and not z['wrist'].any()


def test_balanced_crossing_and_yoke():
    d = job._read(job.ROOT/'results.json')
    assert all(job.digest(k)==v for k,v in d['pins'].items())
    assert score.criteria(d['stats'])==d['criteria']
    assert len(d['stats'])==9
    for i in range(3):
        rows = job._read(job.ROOT/f'trial-{i}.json.gz')['rows'][1:]
        for j in range(3):
            donors = [r['groups'][j] for r in rows]
            by_id = {g['id']:g for g in donors}
            assert set(by_id)=={g['yoked'] for g in donors}
            for r,g in zip(rows,donors):
                match = by_id[g['yoked']]
                assert g['source']==j and r['id']!=g['id']
                assert g['half']==match['half']
                assert (g['lesson']['error'] is None)==(match['lesson']['error'] is None)
                assert g['results']['frozen']==r['original']
            counts = d['stats'][f'{j}-{i}']
            assert len(rows)==counts['n']
            for k in job.ROLES:
                a = counts['scores'][k]
                assert a==score.compare(list(zip(rows,donors)),k)
                assert a['legal']==a['net']+counts['scores']['frozen']['legal']
