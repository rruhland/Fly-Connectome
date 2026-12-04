from scripts.experimental import tt466_reactive_streak as t
from scripts.experimental.tt4_transfer_trial import _read, _write


def profile(n=400,k=396,span=1.,width=10):
    return dict(
        all=dict(legal=n,answered=k,rate=k/n),
        widths={w:dict(answered=width) for w in t.WIDTHS},
        flight=dict(actual_reply_quantiles_10_50_90={p:[0.,.5*span,span] for p in t.AXES}),
    )


def test_gate_is_observed_rate_and_count_plus_measured_variation():
    stock=profile(k=385)
    assert t.gate_metrics(stock,profile())["passed"]
    assert not t.gate_metrics(stock,profile(n=399,k=399))["passed"]
    assert not t.gate_metrics(stock,profile(k=395))["passed"]
    assert not t.gate_metrics(stock,profile(span=.79))["passed"]
    assert not t.gate_metrics(stock,profile(width=0))["passed"]


def test_outer_opponent_context_preserves_match_and_two_independent_counts(tmp_path,monkeypatch):
    plan=dict(checkpoints=dict(carried="frozen"))
    gate=tmp_path/"gate.json"
    pp=tmp_path/"plan.json"
    receipt=dict(opponent_sha256="locked-candidate")
    _write(gate,receipt)
    _write(pp,plan)
    monkeypatch.setattr(t,"ROOT",tmp_path)
    monkeypatch.setattr(t,"PLAN",pp)
    monkeypatch.setattr(t,"GATE",gate)
    monkeypatch.setattr(t.match.motor,"WORLD",("current-court",))

    def serve(plan,i,j):
        return dict(id=20+j),dict(id=20+j)
    def landing(side,time):
        return dict(kind="legal_return",side=side,time=time)
    def fitted(world,card,shot,role,count):
        assert t.opponent.Native.advance is not stock_advance
        assert (world,role)==("current-court","carried")
        events=[landing(1,1.),landing(-1,2.)]
        won=card["id"]==20
        if won:
            events.append(landing(1,3.))
        events.append(dict(kind="point",winner=1 if won else -1,time=4.,reason="floor"))
        counter=t.match.PointCounter(count)
        counter.observe(events)
        return dict(card=card,shot=shot,actions=[[0.]*6],events=events,**counter.finish())
    stock_advance=t.opponent.Native.advance
    monkeypatch.setattr(t.match,"serve",serve)
    monkeypatch.setattr(t.match,"play_one",fitted)
    t.run_stream(plan,0,receipt)
    assert t.opponent.Native.advance is stock_advance
    r=_read(t.stream_path(0))
    assert r["returns"]==1 and r["complete"]
    assert [x["reason"] for x in r["points"]]==["opponent_miss","arm_fault"]
    assert [t.native.native_stats(x["events"])["near"] for x in r["points"]]==[1,0]
    assert r["points"][1]["opening_count"]==1


def test_real_plan_has_balanced_and_unique_openings_and_reproducible_future_serves():
    r=_read(t.PLAN)
    cs=r["assessment"]
    assert len(cs)==t.STARTS
    assert [c["exposure"] for c in cs].count("compact")==6
    assert [c["exposure"] for c in cs].count("lateral")==6
    assert len({c["id"] for c in cs})==t.STARTS
    assert len({c[k] for c in cs for k in ("seed","reply_seed")})==2*t.STARTS
    assert not {c["id"] for c in cs} & set(r["continuation_ids"])
    for i in (0,11):
        for j in (0,1,2):
            assert t.match.serve(r,i,j)==t.native.required_serve(r,i,j)
