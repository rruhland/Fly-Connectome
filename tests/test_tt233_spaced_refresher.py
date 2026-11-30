from scripts.experimental import tt233_spaced_refresher as study


def test_recent_immutable_fork_keeps_fixed_reopening_roster_and_source_gate():
    p=study._read(study.PLAN)
    archive=study._read(study.prior.PLAN)
    assert p["gate"]==dict(short_held_endpoint=158,unrestricted_held_endpoint=86,passed=True)
    assert p["elapsed_full_games"]==80 and p["start_serial"]==596
    assert p["practice"][:8]==archive["practice"][48:56]
    assert p["reopen"]==archive["practice"][56:64]
    assert p["assessment"]==archive["assessment"] and len(p["assessment"])==16
    present={c["id"] for c in p["practice"]}
    assert len(present)==8 and not present&{c["id"] for c in p["reopen"]+p["assessment"]}
    for k in range(0,len(p["practice"]),8):
        assert {c["id"] for c in p["practice"][k:k+8]}==present
    for k in ("seed","reply_seed"):
        assert len({c[k] for c in p["practice"]})==len(p["practice"])


def test_exact_45_physical_receives_with_no_capped_miss():
    p=study._read(study.PLAN)
    a=study.control()
    assert (a["dose"],a["earned"])==(45,37)
    d=study._read(study.CAP_BANK)
    assert len(d["rows"])==17 and d["actual_receives"]==45
    assert study._hash(study.weights(study.CAP_BANK))==d["checkpoint_sha256"]
    assert d["rows"][0]["drill"]["original_prefix_exact"]
    running=0
    for r in d["rows"]:
        cap=study.drill.dynamic_cap(running,45)
        li=study.drill.interpret(r,cap)
        running+=li["offered"]
        assert running==r["drill"]["cumulative_attempts"]
        if li["deliberate_stop"]:
            assert li["missed"]==0 and r["drill"]["insulated_from_milestone"]
    assert running==45
    assert d["cards"]==p["practice"][:17] and d["rows"][-1]["drill"]["cap_alternations"]==4


def test_all_presealed_full_points_are_paid_and_frozen_as_assigned():
    p=study._read(study.PLAN)
    r=study._read(study.ROOT/"results.json")
    d=study._read(study.OPEN_LIVE)
    m=study._read(study.CAP_BANK)["rows"][-1]["memory"]["after"]
    after=study.open_arm.id_line(d,p["reopen"],m,False)
    study.open_arm.id_line(study._read(study.EXAM),p["assessment"],after,True)
    assert [r["reopening_scores"][k]["own"] for k in ("uninterrupted","refresher")]==[73,34]
    assert [r["held"][k]["own"] for k in ("uninterrupted","refresher")]==[88,77]
    assert not r["positive_retained_screen"]
    assert r["refreshed"]["final_serial"]==621
    assert r["refreshed"]["retained_rows"]==dict(same_ancestor=425,earned_capped=185,earned_after_open=158)
    assert not study._read(study.ROOT/"verification.json")["proofs"]
