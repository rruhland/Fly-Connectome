"""Practice-only CL2098 fixtures. No learner, allocation or court launched."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from scripts.continual import new_matches98 as feed, new_matches98_match as match
from scripts.continual import new_matches98_referee as ref, new_matches98_score as score

BASE = feed.Source(2098,2)


def point(i,j,opening,awards,winner):
    card,shot = BASE.serve(i,j)
    times = list(range(1,len(awards)+1))
    events = [dict(kind="legal_return",time=t,side=s) for s,t in zip(awards,times,strict=True)]
    terminal = dict(kind="point",winner=winner,time=len(times)+1) if winner else dict(kind="let",time=1)
    events.append(terminal)
    offers = len(times)//2
    earned = times[2::2]
    reason = ("let" if not winner else "no_playable_feed" if not offers else
              "arm_fault" if winner==-1 else "opponent_miss")
    delivered = [dict(leg=k,near_landed=k<len(earned),near_bounce=events[1+2*k],
                      far_contact=dict(side=-1),near_contact=dict(side=1))
                 for k in range(offers)]
    requests = [dict(leg=k,selected_index=int(k==1)) for k in range(offers)]
    return dict(card=card,shot=shot,point_index=j,events=events,offers=offers,reason=reason,
                counted_times=earned,opening_count=opening,closing_count=opening+len(earned),
                terminal=terminal,placements=dict(card=card,delivered=delivered,requested=requests))


def games():
    first = [point(0,0,0,[],0),point(0,1,0,[1],1),point(0,2,0,[1,-1,1],1),
             point(0,3,1,[],-1),point(0,4,1,[1,-1,1,-1],-1)]
    return [dict(complete=True,points=first,returns=2),
            dict(complete=True,points=[point(1,0,0,[1,-1],-1)],returns=0)]


def test_address_limit_uniqueness_and_reproducibility():
    cases = [(feed.Source(2098,65536,w),i,j)
             for w in feed.WINDOWS for i in (0,1,65535) for j in (0,1,2,65535)]
    seen, states = set(),set()
    for s,i,j in cases:
        c,q,attempt = s.draw(i,j)
        assert s.serve(i,j)==feed.serve(s.recipe(),i,j)
        assert c["exposure"]==("compact","lateral")[i%2]
        ids = {c["id"],c["seed"],c["reply_seed"],s.address(i,j)+3}
        assert len(ids)==4 and seen.isdisjoint(ids)
        assert min(ids)>=2**51 and max(ids)<2**53
        assert feed.fingerprint(q) not in states
        seen.update(ids)
        states.add(feed.fingerprint(q))
        rng = np.random.Generator(np.random.PCG64(s.address(i,j)+3))
        for _ in range(attempt-1):
            assert not feed.eligible(feed.proposal(rng),s.window)
        assert feed.proposal(rng)==tuple(q[k] for k in feed.FIELDS)
    assert BASE.serve(0,0)==cases[0][0].serve(0,0)
    assert feed.Source(2099,2).address(0,0) not in seen


def test_reject_ambiguous_and_out_of_bounds():
    for i,j in ((True,0),(-1,0),(2,0),(1,1.0),(1,65536)):
        with pytest.raises(ValueError):
            BASE.serve(i,j)
    for study,n in ((2097,1),(2**14,1),(2098,0),(2098,65537)):
        with pytest.raises(ValueError):
            feed.Source(study,n)
    with pytest.raises(ValueError):
        feed.source(dict(BASE.recipe(),outcomes=[]))
    q = [.0,-1.2,.45,.3,5.,1.]
    assert feed.eligible(q,"strict")
    q[3] = feed.LO[3]
    assert feed.eligible(q,"shell") and not feed.eligible(q,"strict")
    q[3] = feed.EDGE_LO[3]
    assert not feed.eligible(q,"expanded")
    with patch.object(feed,"proposal",return_value=q):
        with pytest.raises(RuntimeError):
            BASE.serve(0,0)


def test_referee_counts_only_played_returns_and_preserves_zeros():
    result = ref.history(BASE,games())
    assert (result["median"],result["zeros"],result["reply_fraction"])==(1,1,.5)
    assert result["totals"]==dict(score=2,serves=6,legal_feeds=4,openings=3,no_feeds=3,
        opponent_misses=1,replies=1,fallback=1,opening_fallback=0)
    no_scores = [dict(points=[point(i,0,0,[1,-1],-1)],returns=0,complete=True) for i in range(2)]
    assert ref.history(BASE,no_scores)["reply_fraction"] is None


def test_referee_rejects_denominator_and_score_changes():
    for records in (games()[:-1],games()[::-1],games()*2):
        with pytest.raises(ValueError):
            ref.history(BASE,records)
    for change in (lambda p:p.update(opening_count=1),lambda p:p.update(closing_count=4),
                   lambda p:p["events"][-1].update(kind="timeout"),
                   lambda p:p["events"][0].update(side=-1),
                   lambda p:p["events"].append(dict(kind="let",time=9)),
                   lambda p:p["placements"]["delivered"].clear(),
                   lambda p:p["card"].update(seed=0), lambda p:p["shot"].update(pos_x=0)):
        g = games()
        change(g[0]["points"][2])
        with pytest.raises(ValueError):
            ref.history(BASE,g)
    g = games()
    g[0]["points"].append(point(0,5,2,[1,-1],-1))
    with pytest.raises(ValueError):
        ref.history(BASE,g)
    g = games()
    g[0]["points"].pop()
    with pytest.raises(ValueError):
        ref.history(BASE,g)


def test_scoped_stream_and_witness_refuse_wrong_family_and_restore():
    old = object()
    m = SimpleNamespace(serve=old)
    w = SimpleNamespace(required_serve=old)
    d = ref.schedule(BASE)
    with match.streams(d,m,w):
        for j in (1,0,500):
            assert m.serve(d,0,j)==w.required_serve(deepcopy(d),0,j)==BASE.serve(0,j)
        other = deepcopy(d)
        other["assessment"].reverse()
        with pytest.raises(ValueError):
            w.required_serve(other,0,0)
        with pytest.raises(ValueError):
            m.serve(other,0,0)
    assert w.required_serve is old and m.serve is old
    with pytest.raises(ValueError):
        with match.streams(other,m,w):
            pass


def test_precommitment_detects_changes_without_sealing_or_enrollment(tmp_path):
    study = match.Study(tmp_path,SimpleNamespace(),2,Path(__file__))
    intent = dict(roles=["carry","frozen"],pins={},donor={})
    plan = dict(lock=feed.digest(intent),deck=ref.schedule(BASE))
    # Spent practice only. In-memory reads, no reservation files.
    with (patch.object(match.Study,"source",BASE),patch.object(match.Study,"intent",return_value=intent),
          patch.object(Path,"read_bytes") as reader):
        reader.side_effect = [json.dumps(intent),json.dumps(plan)]
        assert study.checked({})==plan["deck"]
        plan["deck"]["assessment"].reverse()
        reader.side_effect = [json.dumps(intent),json.dumps(plan)]
        with pytest.raises(ValueError):
            study.checked({})
        reader.side_effect = [json.dumps(dict(intent,roles=["carry"]))]
        with pytest.raises(ValueError):
            study.checked({})


def test_registered_native_and_sampling_probes():
    rows = json.loads(gzip.decompress(score.OUTPUT.read_bytes()))
    result = score.check(rows)
    saved = json.loads(score.SUMMARY.read_bytes())
    assert all(saved[k]==v for k,v in result.items())
    assert result["verified"]==16 and result["completed"]==256 and result["commissioned"]
    assert result["panels"]["strict"]["all"]["availability"]==120
    for row in rows["rows"]:
        assert ref.check_point(row["point"],0)[0]==0
    sample = json.loads((score.ROOT/"sample.json").read_bytes())
    assert sample["uniqueness"]["fingerprints"]==71680
    assert score.pins(sample["pins"])==sample["pins"]
    rows["rows"][0]["i"] = 1
    with pytest.raises(ValueError):
        score.check(rows)


def test_credit_and_synthetic_serves_against_both_tt462_paths():
    before = sys.getrecursionlimit()
    try:
        sys.setrecursionlimit(7800)
        from scripts.experimental import tt462_streak_match as m, tt462_streak_witness as w
        deck = ref.schedule(BASE)
        with match.streams(deck,m,w):
            for i,g in enumerate(games()):
                assert m.verify_stream(g,deck,i)==g["returns"]
                opening = 0
                for j,p in enumerate(g["points"]):
                    assert w.required_serve(deck,i,j)==(p["card"],p["shot"])
                    count = w.validate_record(dict(stats=w.native_stats(p["events"])),p,opening)
                    opening = count["closing"]
                assert opening==g["returns"]
    finally:
        sys.setrecursionlimit(before)


def test_replacement_denominator_including_twice_unavailable_start():
    saved = json.loads((score.ROOT/"replacement.json").read_bytes())
    initial = json.loads(gzip.decompress(score.OUTPUT.read_bytes()))
    assert score.pins(saved["pins"])==saved["pins"]
    assert len(saved["extra"])==14
    for s in score.PROBES:
        games = [dict(points=[r["point"]],complete=True,returns=0)
                 for r in initial["rows"] if r["window"]==s.window]
        for r in saved["extra"]:
            if r["window"]!=s.window:
                continue
            g = games[r["i"]]
            assert r["j"]==len(g["points"])
            g["points"].append(r["point"])
            for key in ("events","placements"):
                assert r["proof"][key]==feed.digest(r["point"][key])
        assert ref.history(s,games)==saved["panels"][s.window]
        assert saved["panels"][s.window]["zeros"]==128
        if s.window=="strict":
            assert max(len(g["points"]) for g in games)==3


def test_opponent_target_diagnostics_use_all_previous_context_pairs():
    data = json.loads((score.ROOT/"pressure.json").read_bytes())
    assert score.pins(data["pins"])==data["pins"]
    assert sum(data["families"].values())==data["n"]==128*24
    assert 0<data["changed_side"]<data["changed"]<data["n"]
