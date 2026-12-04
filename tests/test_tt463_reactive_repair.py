import numpy as np

from scripts.experimental import tt463_archive_trial as trial
from scripts.experimental import tt463_reactive_repair as x


def test_expanded_preview_windows_allow_outboard_and_behind_physical_reach_not_low_table():
    def r(t,ax,y,z):return [t,ax,y,z,0.,1.5,0.,0.,0.,0.]
    before=np.array([r(.40,.51,.45,.79),r(.45,-.99,1.01,1.32),r(.55,.35,1.54,.775),r(.07,.2,1.2,1.2)])
    got=x.windows(before,.7625,1.37)
    assert np.array_equal(got,before[[1,2]])


def test_native_misses_are_recovered_beyond_net_only_without_changing_preserved_feed():
    p,_=trial.seal();f=trial._read(trial.RAW);o=trial._read(trial.ROOT/'results.json')
    assert f['plan']==trial._hash(trial.PLAN) and len(f['rows'])==len(p['recruited'])
    assert set(o['new_matched_far_replies'])=={4078,4804,13098}
    assert o['all_clear'] and all(o['protected'].values())
    r=next(r for r in f['rows'] if r['id']==4078)
    assert r['runs'][-1]['placements']['delivered'][-1]['far_contact']['ball'][0]<-.95
    assert r['runs'][-1]['preserved_legal_feed'] and r['runs'][-2]['far']==2 and r['runs'][-1]['far']==3
