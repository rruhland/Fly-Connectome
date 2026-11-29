import pytest

from scripts.experimental import tt189_short_exposure as study


def fake(paid,far,offered,last):
    return {
        "score":{"learner":paid,"opponent":far,"returns":paid+far},
        "placements":{"delivered":[{"near_bounce":{"step":50+i},"near_landed":i<paid} for i in range(offered)]},
        "events":[last],
    }


def test_cap_stops_at_reward_and_not_after_far_offer():
    for n,k in [(0,6),(66,6),(67,6),(68,4),(69,2)]:
        assert study.dynamic_cap(n,70)==k
    with pytest.raises(ValueError):
        study.dynamic_cap(70,70)
    caps=study.interpret(fake(3,3,3,{"kind":"legal_return","side":1}),6)
    assert caps["deliberate_stop"] and caps["on_own_landing"]
    assert (caps["offered"],caps["paid"],caps["missed"]) == (3,3,0)
    with pytest.raises(ValueError):
        study.interpret(fake(2,3,3,{"kind":"legal_return","side":-1}),6)
    with pytest.raises(ValueError):
        study.interpret(fake(2,3,3,{"kind":"legal_return","side":-1}),5)
    foot=fake(3,3,3,{"kind":"legal_return","side":1})
    foot["events"].append({"kind":"separation","collider":"table"})
    assert study.interpret(foot,6)["on_own_landing"]
    foot["events"].append({"kind":"contact","side":-1})
    with pytest.raises(ValueError):
        study.interpret(foot,6)


def test_natural_terminal_is_the_only_way_to_complete_a_missed_try():
    natural=study.interpret(fake(2,3,3,{"kind":"point","reason":"learner_fault"}),6)
    assert natural["physical_terminal"] and not natural["deliberate_stop"]
    assert (natural["offered"],natural["paid"],natural["missed"]) == (3,2,1)
    no_delivery=study.interpret(fake(0,0,0,{"kind":"point","reason":"opponent_fault"}),2)
    assert no_delivery["offered"]==no_delivery["missed"]==0


def test_practice_exposure_and_decks_are_sealed_before_execution():
    p=study._read(study.PLAN)
    old=study._read(study.STANDARD)
    assert p["practice"][:48]==old["cards"]
    ids={c["id"] for c in old["cards"]}
    for i in range(0,len(p["practice"]),48):
        assert {c["id"] for c in p["practice"][i:i+48]}==ids
    assert len({c["reply_seed"] for c in p["practice"]})==len(p["practice"])
    assert p["doses"]=={"70":{"historical_games":12,"offered":70,"paid":58,"missed":12},
                        "294":{"historical_games":48,"offered":294,"paid":247,"missed":47}}
    assert [len(p[f"exam{n}"]) for n in study.BOUNDARIES]==[24,32]
    assert not ids&{c["id"] for n in study.BOUNDARIES for c in p[f"exam{n}"]}


def test_exact_early_native_boundary_and_untouched_frozen_exam():
    p=study._read(study.PLAN)
    d=study.audit_drills(70,p)
    assert d["serial"]==p["first_serial"]+27
    assert all(r["drill"]["original_prefix_exact"] for r in d["rows"][:3])
    assert d["rows"][-1]["drill"]["cap_alternations"]==2
    assert d["rows"][-1]["drill"]["offered"]==1
    x=study._read(study.ROOT/"early-results.json")["doses"]["70"]
    assert [(x["exams"][k]["own"],x["exams"][k]["opponent"]) for k in ("start","long","short")]==[(187,211),(125,149),(115,139)]
    assert x["pairs"]["long->short"]["same"]["outcomes"].get("1_to_0")==1
    assert not x["pairs"]["long->short"]["same"]["outcomes"].get("0_to_1",0)


def test_final_short_course_has_equal_exposure_and_actual_rescue_proofs():
    p=study._read(study.PLAN)
    d=study.audit_drills(294,p)
    assert d["serial"]==p["first_serial"]+123
    assert d["rows"][:27]==study._read(study.boundary(70))["rows"]
    assert d["rows"][-1]["drill"]["cap_alternations"]==2
    assert d["rows"][-1]["drill"]["physical_terminal"] and d["rows"][-1]["drill"]["missed"]==1
    x=study._read(study.ROOT/"results.json")["doses"]["294"]
    assert [(x["exams"][k]["own"],x["exams"][k]["opponent"]) for k in ("start","long","short")]==[(115,145),(225,255),(171,201)]
    s,l=(x["train"][k] for k in ("short","long"))
    assert (s["offered"],l["offered"],s["new_fragments"],l["new_fragments"])==(294,294,1079,1080)
    assert s["points_capped"]==71 and "3+" not in s["coverage"]["after_own_returns"]
    assert x["pairs"]["start->short"]["same"]["outcomes"].get("0_to_1")==2
    assert x["bank"]["short"]["starting_rows_left"]==x["bank"]["full"]["starting_rows_left"]==0
    r=study._read(study.ROOT/"verification.json")["proofs"]
    for f,h in r.items():
        assert study._hash(study.ROOT/f)==h
        v=study._read(study.ROOT/f)
        assert v["launches"]==1 and v["clearance"]["penetration_samples"]==0
