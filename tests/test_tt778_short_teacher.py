from pathlib import Path
from scripts.experimental import tt778_short_teacher as J, tt777_rate_slack as R
from scripts.experimental.tt4_transfer_trial import _read,_hash
from scripts.experimental.tt19_view_full_game import digest_json


def test_rate_space_trial_deduplicates_receipts_and_stops():
    s = _read(R.ROOT/'summary.json')
    assert s['protocol']==_hash(R.PLAN)
    assert not s['advance']
    unique = {r['uid']:r for r in s['rows']}
    assert R.study(list(unique.values()))==s['distinct']
    assert len(unique)==15


def test_teacher_matched_all_short_game_terminals_from_same_live_history():
    s = _read(J.ROOT/'summary.json')
    report = _read(J.ROOT/'contact.json')
    assert s['protocol']==_hash(J.PLAN)
    for z in (report,_read(J.PLAN)):
        assert all(_hash(Path(f))==h for f,h in z['pins'].items())
    material = J.material()
    assert len(material)==len(s['files'])==len(report['rows'])==16
    for i,(src,h,r) in enumerate(zip(material,s['files'],report['rows'],strict=True)):
        path = J.ROOT/f'lesson-{i:02}.json.gz'
        assert _hash(path)==h
        lesson = _read(path)
        assert lesson['case']==src['case']
        assert lesson['replay']['commands']==digest_json(lesson['tape'])
        assert lesson['history'][:15]==src['history'][:15]
        assert lesson['replay']['legal']==r['won']
        assert src['case']['score']<30 and not r['legal']
        for t in ('hit','coach_hit'):
            assert r[t] is None or r['times'][-1]<r[t]
    assert sum(r['won'] for r in report['rows'])==13
    assert sum(r['won'] and r['exposure']=='lateral' for r in report['rows'])==9
    assert report['census']['fault']['down']==8 and report['census']['paid']['down']==0
