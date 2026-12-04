import numpy as np

from scripts.experimental import tt505_earned_prefix as p,tt505_paid_pupil as pupil
from scripts.experimental import tt505_temporal_gate as cheap,tt505_prefix_witness as replay
from scripts.experimental.tt4_transfer_trial import _hash,_read


def test_inward_public_search_cue_does_not_include_cheap_only_earlier_frames():
    x=np.array([.1,-.47,1.25,.2,-3.2,.1]);assert not p.eligible_search(x)
    b=x.copy();b[1]=-.505;assert p.eligible_search(b)
    b[4]=1.5;assert not p.eligible_search(b) and not p.eligible_search(None)


def test_exact_posed_lesson_keeps_issued_command_without_using_release_as_input():
    anchor=np.zeros(17);body=np.zeros(22);u=[.25,-.16,.04,.30,-.34]
    sample=dict(anchors=[dict(group=1,key=anchor,score=1)],windows=[dict(group=1,key=body,action=u)]);
    assert np.array_equal(p.live_model(sample,anchor,body),u)
    assert not np.any(p.live_model(sample,anchor,body+1.))
    assert not np.any(p.live_model({**sample,'exclude':[1]},anchor,body))


def test_actual_short_teacher_prefix_has_unassisted_finish_after_material_choice():
    if not p.RESULT.exists():return
    q=_read(p.RESULT);plan=p.seal();
    assert len(q['rows'])==12 and len({z['group'] for z in q['rows']})==12
    assert q['cheap']==_hash(p.CHEAP) and q['search']==_hash(p.SEARCH)
    assert {s['id'] for s in plan['held']}.isdisjoint({z['group'] for z in q['rows']})
    W=q['statistics'];assert W['new_powered_teacher']==2 and W['lost_search']==0 and W['lost_cheap']==1
    for r in q['rows']:
        for s in r['data'].values():
            if s['earned']:
                assert s['legal'] and s['handoff_clocks']>=4. and s['active_material']>0
    if cheap.LOO.exists():
        s=_read(cheap.LOO);assert not s['fixed'] and not s['learnt']
    if pupil.SCORE.exists():
        a=_read(pupil.SCORE);assert a['teacher']==_hash(p.RESULT)
        if not a['exam']:assert not pupil.HELD.exists()


def test_native_seed_after_early_assistance_gets_real_powered_continuations():
    if not replay.OUT.exists():return
    s=_read(replay.OUT);assert s['clear'] and s['id']==4427 and s['receipt']==13
    assert [s['stats'][k]['stats']['answered'] for k in ('stock','cheap','search')]==[12,13,33]
    assert s['earned_after_handoff']>10. and 1<=s['actual_search_material_clocks']<=10


def test_autonomous_release_excluded_gain_does_not_promote_the_model():
    path=p.ROOT/'native-autonomous-witness.json'
    if not path.exists():return
    g=_read(path);assert g['clear'] and g['id']==7682
    assert [g['proofs'][r]['stats']['answered'] for r in ('stock','pupil')]==[8,9]
    assert g['comparison']['actual_teacher_distinct']==0 and g['comparison']['handoff_clocks']>7.
    assert not _read(pupil.SCORE)['exam'] and not p.PUPIL.exists()
