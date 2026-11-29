from scripts.experimental import tt134_teacher_state as teacher
from scripts.experimental import tt134_vertical_receiver as causal


def test_exact_native_teacher_recovers_wrong_public_contact_classification():
    d=teacher._read(teacher.OUT)
    assert d["complete"] and d["exact_native_matches_both"]
    for r in d["rows"]:
        a,b=r["physical"],r["variants"]
        assert b["public-optical"]["legal"] and b["whole-body"]["legal"]
        assert not b["height-vz-only"]["legal"] and not b["whole-ball"]["legal"]
        assert not a["legal"] and not b["exact-native"]["legal"]
        assert abs(b["exact-native"]["contact_s"]-a["contact_s"])<1e-10
        assert abs(b["exact-native"]["radial_m"]-a["radial_m"])<1e-10


def test_causal_nearby_aims_are_separate_from_training_offers():
    doc=teacher._read(causal.PLAN)
    pre=teacher.tt.preflight()
    for item in doc["arrivals"]:
        old=pre["roster"][item["index"]]["card"]
        assert item["card"]["id"]==old["id"]
        assert teacher.tt.tt.draw(item["card"],0,"random",None)[0]!=teacher.tt.tt.draw(old,0,"random",None)[0]


def test_only_vertical_forward_coordinates_change_and_no_distinct_improvement_is_claimed():
    d=teacher._read(causal.OUT)
    assert d["complete"] and len(d["rows"])==2
    for r in d["rows"]:
        assert r["ordinary_full"]["first_pay"]
        a,b=[r["decision"]["arms"][m] for m in causal.MODES]
        assert all(a["causal_pv"][i]==b["causal_pv"][i] for i in (0,1,3,4))
        for i in (2,5):
            truth=r["oracle_for_report_only"][i]
            assert abs(b["causal_pv"][i]-truth)<abs(a["causal_pv"][i]-truth)
        for x in r["branches"].values():
            if x["issued"]:
                assert x["physical"]["matched_near_bounce"] and x["physical"]["clearance"]["penetration_samples"]==0
        assert a["action"]==b["action"] or b["action"] is None
