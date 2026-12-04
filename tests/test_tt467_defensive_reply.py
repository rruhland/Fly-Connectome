from scripts.experimental import tt467_archive_test as trial
from scripts.experimental import tt467_defensive_reply as defense


def test_only_paid_physical_and_reachable_fallback_earned_a_new_reply():
    trial.check();x=trial._read(trial.OUT);s=trial._read(trial.ROOT/'results.json')
    assert s['gains']==[10388] and s['native_clear'] and all(s['protected_unchanged'].values())
    a,b=x['rows'][:2]
    assert a['id']==13845 and not a['genuine_gain'] and a['defensive_attempts'][0]['native_legal_outward_bounce']==6
    assert b['id']==10388 and b['new']['preserved_legal_feed'] and b['prior_native_far']==1 and b['new']['far']==2
    y=b['defensive_attempts'][0]
    assert y['mode']==defense.PROFILE and y['accepted'] and y['certified_reachable']==1
    assert y['support']['cad_clearance_m']>=.008 and abs(y['support']['state'][5])>=2.15
