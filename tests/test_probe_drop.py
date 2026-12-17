import numpy as np
from scripts.continual import probe_drop_score as audit


def test_held_transfer_inputs_and_first_release_integrity():
    d = audit._read(audit.ROOT/'results.json')
    assert all(audit.digest(k)==v for k,v in d['pins'].items())
    assert all(d[k]==v for k,v in audit.summarize(d['rows']).items())
    for i,g in enumerate(d['rows']):
        assert set(g)==set(audit.ROLES)
        for v in g.values():
            assert v['seed']==31893000+i
            assert bool(v['invalid'])==(v['nearest'][2]<=0)
            assert v['flights']==(0 if v['invalid'] else v['raw'])
        assert g['empty']['change'] is None


def test_donors_use_identical_public_table_observations():
    for slot in range(2):
        v = audit.job.maps(slot,set())
        for k,role in ((slot,'carry'),(slot+2,'short')):
            d = audit._read(audit.job.study.ROOT/f'live-{k}.json.gz')
            # The first full observation is identical in both compared players.
            # The second start is the first short observation of that same map.
            g = d['games'][int(role=='short')]
            np.testing.assert_array_equal(g['requests'][0]['transform'],v[role])
