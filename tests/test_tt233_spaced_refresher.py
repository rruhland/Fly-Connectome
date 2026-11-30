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
