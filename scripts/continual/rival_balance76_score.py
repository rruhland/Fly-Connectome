"""CL2076. Audit the intervention clock, matched native continuations and coverage."""
from pathlib import Path
import gzip
import json
from time import process_time

import numpy as np

from . import rival_balance76 as actor, rival_reply45_score as judge
from .rival_balance76 import ROOT
from .rival_reversal_encoder import pins

ROLES = ("stock", "hold", "both")


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def known(files):
    seen = set()
    for stage in ("development", "additional"):
        path = ROOT.parent/"cl2072_rival_arc"/f"{stage}.json.gz"
        files.add(path)
        for panel in read(path)["panels"].values():
            seen.update(r["flight"] for r in panel)
    return seen


def readings(y):
    """Post hoc optical estimates on the original public stream, including failed approaches."""
    cue = y["cues"][0]["choice"]["f"]
    public = [v[1] for v in y["obs"][:46]]
    clock = actor.arc.prior.Reading(cue, "stock")
    for packet in public:
        if clock.read(packet) is not None:
            break
    second = None
    if clock.first is not None:
        k = clock.first[0]+4
        if k < len(public):
            after = actor.arc.prior.second(k, public[k])
            if after is not None:
                second = (k, after)
    final = actor.arc.prior.camera.measurement(public)
    def report(data):
        if data is None:
            return None
        k, f = data
        return dict(at=k, side=float(f[0]), height=float(f[1]), arrival=float(60*f[2]))
    return dict(cue=report((0, cue)), first=report(clock.first), later=report(second), last=report(final))


def audited(r):
    """Keep exact command differences separate from roundoff-sized differences."""
    result = r["results"]
    assert set(result) == set(ROLES)
    commands = {role: np.asarray(y["action"]) for role, y in result.items()}
    labels = {role: judge.extract(y) for role, y in result.items()}
    shared = min(y["ticks"] for y in result.values())
    n = r["n"]
    for key, y in result.items():
        assert y["cue"] == result["stock"]["cue"]
        if key != "stock":
            n = min(n, y["review"]["length"])
        hit = y["first"]["near_contact"]
        if hit is not None:
            n = min(n, hit["step"]-y["cue"])
    assert 3 < n <= shared
    def difference(first, second):
        a, b = commands[first], commands[second]
        m = min(len(a), len(b))
        diff = np.max(abs(a[:m]-b[:m]), axis=1)
        exact = np.flatnonzero(diff > 0.)
        if len(exact):
            k = int(exact[0])+1
        else:
            assert len(a) == len(b) and labels[first] == labels[second]
            k = m
        assert result[first]["obs"][:k] == result[second]["obs"][:k]
        material = np.flatnonzero(diff > 1.e-9)
        return int(material[0]) if len(material) else None
    changes = {k: difference("stock", k) for k in actor.ROLES}
    pulse = difference("hold", "both")
    if pulse is not None:
        review = result["both"]["review"]
        assert review["at"] is not None and review["at"] == review["renewed"]+4
        assert pulse >= review["at"]
    return dict(index=r["index"], branch=r["branch"], actions=labels, n=n, shared=shared,
                changes=changes, pulse=pulse, readings=readings(result["stock"]),
                reviews={k: result[k]["review"] for k in actor.ROLES})


def motion(raw, rows, bound):
    result = {}
    for role in ROLES:
        segments = []
        for source, r in zip(raw, rows, strict=True):
            y = source["results"][role]
            n = r[bound]
            segments.append(dict(actions=y["action"][:n-1], obs=y["obs"][:n]))
        result[role] = judge.metrics.motion([dict(points=segments)])
    return result


def recorded(files, raw):
    """Compare each live approach with a separate grade from the earlier packets."""
    path = ROOT/"recorded.json.gz"
    files.add(path)
    data = read(path)
    assert pins(data["pins"]) == data["pins"] and len(raw) <= len(data["rows"])
    result = {}
    for role in ROLES:
        changed, touched, won, hits, legal = [], [], [], 0, 0
        for expected, actual in zip(data["rows"][:len(raw)], raw, strict=True):
            assert expected["index"] == actual["index"] and expected["flight"] == actual["flight"]
            assert expected["n"] == actual["n"]
            local, live = (r["results"][role] for r in (expected, actual))
            n = min(expected["n"], len(local["q"]), len(live["action"]))
            if not np.allclose(np.array(live["action"])[:n, :5], local["tape"][:n],
                               atol=1.e-8, rtol=0.):
                changed.append(actual["index"])
            grade = local["grades"][0]
            hits += int(grade["hit"])
            legal += int(grade["win"])
            if grade["hit"] != bool(live["first"]["near_contact"]):
                touched.append(actual["index"])
            if grade["win"] != live["first"]["near_landed"]:
                won.append(actual["index"])
        result[role] = dict(hits=hits, legal=legal, changed=changed,
                            different_hits=touched, different_wins=won)
        if role == "stock":
            assert not (changed or touched or won)
    return result, data["cpu"]


def effects(rows, role, baseline="stock"):
    result = judge.compare(rows, role, baseline)
    new_fallbacks, identical, missing = [], [], []
    for r in rows:
        a, b = [r["actions"][k] for k in (baseline, role)]
        if b["fallback"] and not a["fallback"]:
            new_fallbacks.append(r["index"])
        if b["current"] and not b["reply"]:
            missing.append(r["index"])
        if a["reply"] and b["reply"] and not a["fallback"] and not b["fallback"] and a["request"] == b["request"]:
            identical.append(r["index"])
    return dict(**result, new_fallbacks=new_fallbacks, unanswered=missing, paired_primary=identical)


def subgroup(rows):
    if not rows:
        return dict(n=0)
    out = {role: effects(rows, role) for role in ROLES}
    return dict(n=len(rows), **out, both_vs_hold=effects(rows, "both", "hold"))


def screen(report, role):
    result = report["all"][role]
    common = result["attribution"]["same_requested"]
    approach = report["approach"]
    def jerk(name):
        return approach[name]["measured"]["jerk"]
    return dict(complete=report["complete"], positive_current=result["net"][0] > 0,
                positive_total=result["net"][2] > 0,
                kept_current=result["exposure_losses"][0] == 0, common=result["paired_successor"] >= 0,
                primary=common["gain"] >= common["loss"], hold=result["totals"]["credit"] >=
                report["all"]["hold"]["totals"]["credit"], answered=not result["unanswered"],
                fallback=not result["new_fallbacks"], pressure=result["pressure_ok"],
                clear=result["totals"]["stopped"] == 0, motion=jerk(role) <= 1.05*jerk("stock"))


def score(raw, initial, complete):
    rows = [audited(r) for r in raw]
    seen = set(initial)
    for r, source in zip(rows, raw, strict=True):
        r["distinct"] = source["flight"] not in seen
        seen.add(source["flight"])
    report = dict(complete=complete, all=subgroup(rows), rows=rows,
                  distinct=subgroup([r for r in rows if r["distinct"]]),
                  repeated=subgroup([r for r in rows if not r["distinct"]]),
                  branches={b: subgroup([r for r in rows if r["branch"] == b]) for b in actor.arc.prior.HIGH},
                  approach=motion(raw, rows, "n"), continuation=motion(raw, rows, "shared"),
                  recorded_discrepancies=[[r["index"], role, r["reviews"][role]["difference"]]
                      for r in rows for role in actor.ROLES if r["reviews"][role]["difference"]],
                  failed_original=[r["index"] for r in rows if not r["actions"]["stock"]["current"]])
    report["checks"] = {role: screen(report, role) for role in actor.ROLES}
    return report


def collect(files):
    end, cost, raw, history = 0, 0., [], []
    while (path := ROOT/f"live-{end}.json.gz").is_file():
        files.add(path)
        data = read(path)
        assert pins(data["pins"]) == data["pins"] and data["start"] == end < data["end"]
        end = data["end"]
        history.extend(data["histories"])
        raw.extend(data["rows"])
        cost += data["cpu"]
    assert 0 < end <= 24 and [g["i"] for g in history] == list(range(end))
    assert all(a["after"] == b["before"] for a, b in zip(history, history[1:]))
    assert len(raw) == sum(g["n"] for g in history)
    assert len({tuple(r["index"]) for r in raw}) == len(raw)
    return end, cost, raw


def run():
    files = {Path(__file__), Path(pins.__code__.co_filename), Path(judge.__file__),
             Path(judge.metrics.__file__), Path(actor.__file__)}
    n, cost, raw = collect(files)
    report = score(raw, known(files), n == 24)
    report["recorded"], packet_cost = recorded(files, raw)
    name = "summary.json" if n == 24 else f"prefix-{n}.json"
    with (ROOT/name).open("x") as stream:
        json.dump(dict(**report, games=n, pins=pins(files), cpu=cost+packet_cost+process_time()),
                  stream, allow_nan=False, indent=2)
        stream.write("\n")
    print(n, len(raw), cost, report["checks"])
    for role in ROLES:
        print(role, report["all"][role]["totals"], report["all"][role]["net"])


if __name__ == "__main__":
    run()
