from scripts.experimental import tt707_full_window as M


def test_windows_end_just_before_the_public_cut():
    cases = M._read(M.PLAN)["cases"]
    assert len(cases)==64
    for c in cases:
        i = c["index"]
        p = M._read(M.ROOT/f"prefix-{i:02}.json.gz")
        assert p["protocol"]==M._hash(M.PLAN) and p["i"]==i
        start = M._read(M.B.source(i,0))["cut"]
        h = p["history"]
        assert [v["t"] for v in h]==list(range(start["t"]-14,start["t"]))
        assert h[-1]["q"]==start["prev"]
