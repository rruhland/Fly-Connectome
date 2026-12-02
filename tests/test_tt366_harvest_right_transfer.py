from pathlib import Path

from scripts.experimental import tt366_harvest_right_transfer as t


def test_geometry_quota_has_distinct_sources_without_return_labels():
    p=t._read(t.PLAN)
    pool=p['eligible_inventory']
    assert len(pool)==10
    assert len(p['cases'])==len({r['release'] for r in p['cases']})==4
    assert p['cases']==t.distinct(pool)
    assert all('paid' not in r and 'touch' not in r for r in pool)
    assert all(t.local.fits(q['receive_line']) and q['leg']<=12 for q in p['cases'])
    assert (15745,2) not in {(r['release'],r['leg']) for r in p['cases']}


def test_all_completed_same_ball_branches_and_legal_score_accounting():
    z=t._read(t.RESULT)
    assert z['protocol_sha256']==t._hash(t.PLAN)
    assert z['primary_complete'] and z['assigned']==z['independent_release_count']==4
    exact=z['roles']['carried']
    assert all(a['earlier_earned'] and a['actual_same_local'] for a in exact)
    assert all(a['active_outcome_point_ended'] for a in exact)
    assert sum(not a['entry_target']['paid'] for a in exact)==1
    assert z['gains']==[[11725,3]] and z['losses']==[]
    normal=z['roles']['ordinary']
    assert len(normal)==4 and all(q['actual_same_local'] for q in normal)
    assert not [a for a in normal if a['powered_exact_gain']]
    assert [a['case']['release'] for a in normal if a['exact_loss']]==[12004]
    for a in exact:
        physical,digest=a['active']['source_actions']
        assert t._hash(Path(physical))==digest
        if a['powered_exact_gain']:
            assert a['active']['paid'] and a['active']['powered_answer'] and not a['entry_target']['paid']


def test_clip_identical_physical_target_and_complete_native_CAD_replays():
    p=t.ROOT/'media'
    rec=t._read(p/'11725-comparison.json')
    assert rec['video_sha256']==t._hash(p/'11725-same-fourth-ball.mp4')
    assert rec['start_s']<rec['previous_score_s']<rec['far_strike_s']<rec['incoming_legal_bounce_s']
    assert rec['incoming_legal_bounce_s']<rec['new_near_legal_award_s']<rec['powered_reply_landed_s']<rec['final_frame_s']
    a,b=rec['panes']
    assert a['actual_receipt']==b['actual_receipt']
    assert a['full_score']==[3,4] and b['full_score']==[10,10]
    assert not any(x['CAD_clearance']['penetration_samples'] for x in rec['panes'])
