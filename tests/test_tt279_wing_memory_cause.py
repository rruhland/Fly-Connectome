from scripts.experimental import tt279_sparse_credit as sparse
from scripts.experimental import tt279_wing_diagnosis as normal
from scripts.experimental import tt279_return_recovery as recovery
from scripts.experimental.tt49_cumulative_memory import identical, load_rows


t = sparse.base


def test_causal_membership_factorization_and_exact_trajectory_controls():
    old, new, n, first, last = t.split()
    assert (len(old), n, first, last) == (768, 305, 557, 597)
    added = load_rows(t.ROOT / "append-bank.json")
    deleted = load_rows(t.ROOT / "evict-bank.json")
    assert all(identical(a, b) for a, b in zip(old + new[-n:], added, strict=True))
    assert all(identical(a, b) for a, b in zip(old[n:], deleted, strict=True))
    y = {k: t._read(t.ROOT / (k+".json.gz"))["rows"] for k in (*t.KNOWN, *t.VARIANTS)}
    assert [t.first_diff(a, b) for a, b in zip(y["before"], y["after"], strict=True)] == [72, 60]
    for a, b, c, d in zip(*y.values(), strict=True):
        assert len({t.incoming(r) for r in (a,b,c,d)}) == 1
        assert t.exact_controls(a, d) and not t.issued_summary(d)["paid"]
        assert t.issued_summary(c)["answered"]
        assert b["actions"] == c["actions"][:len(b["actions"])]
        assert b["events"] == c["events"][:len(b["events"])]


def test_whole_issued_groups_are_sufficient_but_not_necessary():
    p = t._read(sparse.PLAN)
    d = t._read(sparse.RESULT)
    issued, slate = sparse.tags()
    assert (len(issued), len(slate)) == (4, 14)
    assert p["new_rows"] == dict(issued=19, slate=63)
    assert set(tuple(x) for x in p["issued"]) == issued
    assert d["selected"] == "issued-only"
    assert [p["doses"][k]["inserted"] for k in p["doses"]] == [95, 167, 262]
    old, final, n, _, _ = t.split()
    from_new = [f for f in final[-n:] if f[-1] in issued]
    x = p["sources"]
    for role, expect in (("issued-only", old[19:] + from_new), ("issued-evict", old[19:]),
                         ("without-issued", [f for f in final if f[-1] not in issued])):
        path = t.Path(x[role]["path"])
        actual = load_rows(path)
        assert all(identical(a, b) for a,b in zip(actual,expect,strict=True))
    roles = ("issued-only", "without-issued", *p["doses"])
    for k in (*roles, "issued-evict"):
        rows = sparse.receipt(k,p)["rows"]
        assert [t.issued_summary(r)["answered"] for r in rows] == [k in roles]*2
    assert not any(k.startswith("slate-") for k in d["diagnosis"])


def test_exact_archive_guard_independent_native_and_distinct_normal_outgoing():
    d = t._read(sparse.RESULT)["archive_guard"]
    assert [d["exact"],d["all_paid"],d["any_unmatched_pay"]] == [14,[10,10,10],[]]
    assert all(len(set(x["paid"])) == 1 and len(set(x["touched"])) == 1 for x in d["records"])
    p = t._read(sparse.PLAN)
    prior = sparse.receipt("issued-only",p)["rows"]
    proofs = t._read(sparse.PROOF)["checked"]
    for r, witness in zip(prior,proofs,strict=True):
        assert r["tt243"]["event_sha256"] == witness["event_sha256"]
        assert witness["clearance"]["penetration_samples"] == 0 and witness["returns"] == 3
    n = t._read(normal.OUT)
    assert n["matched_prefix_pay"] == {"0_to_0":4,"1_to_1":12}
    assert n["lost_games"] == n["losses_started_with_two_paid_but_nonidentical_responses"]
    assert len(n["lost_games"]) == 4


def test_recovery_uses_real_public_encoders_prior_to_actual_answer():
    d = t._read(recovery.OUT)["records"]
    for a, b in zip(*d.values(), strict=True):
        assert a["id"] == b["id"] and a["incoming"] == b["incoming"]
        assert a["actuated_legal"] == b["actuated_legal"] == 1
        assert a["far_landing"] != b["far_landing"]
        for r in (a,b):
            frames = r["before_far_encoder_and_rgb_estimate"]
            assert len(frames) >= 45 and all(len(x["q"]) == 6 for x in frames)
            assert r["encoder_200ms"] in frames
