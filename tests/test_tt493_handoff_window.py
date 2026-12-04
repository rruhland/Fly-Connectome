import numpy as np

from scripts.experimental import tt493_handoff_window as t,tt493_handoff_fit as f
from scripts.experimental.tt4_transfer_trial import _hash,_read


def test_assignments_are_new_and_delayed_public_cue_sees_raw_motion_before_stopping():
    p=t.seal();known=set()
    for k,d in p['rounds'].items():
        I={c['id'] for c in d['assessment']};assert len(I)==t.N[k] and not known&I;known|=I
        assert all(i%16==13 for i in I)
    p0=f.enroll();
    assert _hash(t.BASE)==p0['base']
    assert len({q['id'] for q in p0['picks']})==len(p0['picks'])
    for q in p0['picks']:
        a,b=q['cue'][t.EARLY],q['cue'][t.LATE]
        assert b['tick']>=a['tick']+4 and b['visible_history']>=4 and a['n']==b['n']
        assert 5.5<=b['horizon']<=10.5


def test_no_action_at_all_without_empirical_risk_and_signed_benefit():
    z=np.zeros(30);p=np.zeros(31);p[0]=3.
    bank=dict(prob={t.LATE:p.tolist()},choices=np.zeros((3,31)).tolist())
    assert f.Decision(bank)(z) is None
    bank['choices'][1][0]=1.
    assert f.Decision(bank)(z).tolist()==t.OPTIONS[1]
    bank['prob'][t.LATE][0]=-3.
    assert f.Decision(bank)(z) is None


def test_new_powered_delayed_stroke_counts_only_a_real_early_prefix_preserved_effect():
    if not f.RESULT.exists():return
    a=_read(f.RESULT);p=_read(f.CUT);
    assert a['cuts']==_hash(f.CUT)
    L=a['late'];assert L['counts']['trial']==len(p['picks'])*len(t.OPTIONS)
    assert L['counts']['new_powered']==sum(not d['pay'][0] and d['power'][1] for q in L['native_rows'] for d in q['branches'])
    if a['final']:
        assert a['recognition']['counts']['new_answered']>=2 and not a['recognition']['counts'].get('lost_legal',0)
    else:
        assert not f.MODEL.exists() and not (t.ROOT/'held-streaks.json.gz').exists()


def test_native_witness_verifies_full_point_and_distinct_targeted_action():
    witness=t.ROOT/'delayed-native-witness.json'
    if not witness.exists():return
    w=_read(witness);assert w['clear'] and w['cad_samples']>1000
    x=w['comparison']; assert x['pay']==[False,True] and x['power']==[False,True]
    assert [w['proofs'][r]['stats']['near'] for r in ('raw','delayed')]==x['full']
    assert x['full'][1]>x['full'][0]
