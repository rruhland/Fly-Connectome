"""CL433. Score public switching and explicitly separate hindsight opportunities."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from .visible_recovery_trials import ROOT

FORECASTS = Path("artifacts/cl323_opponent_pixels/results.json")
ROLES = ("original", "keep", "early", "late", "crop", "delayed", "body_ball", "shuffle")


def choose(height, delayed=False):
    """A decision uses only the CL323 forecast available at the award receipt."""
    if height < 1.0:
        return "keep"
    return "late" if delayed else "early"


def selections(predictions):
    out = {k: k for k in ("original", "keep", "early", "late")}
    out.update({k: choose(predictions[k][1]) for k in ("crop", "body_ball", "shuffle")})
    out["delayed"] = choose(predictions["crop"][1], delayed=True)
    return out


def summary(rows, role):
    result = Counter()
    delta = Counter()
    for i, r in enumerate(rows):
        selection = r["choices"][role]
        outcome = r["outcomes"][selection]
        awards = outcome["award"]
        won = awards[0]
        before = r["outcomes"]["original"]["award"][0]
        delta[r["launch"]] += won - before
        result.update(dict(legal=won, stable=all(awards), saved=won and not before,
                           lost=before and not won, invalid="invalid" in outcome,
                           low=won and r["low"], first_five=i < 5 and won,
                           first_earned=r["index"][2] == 1 and won,
                           switches=selection in ("early", "late")))
    result["net_without_best"] = sum(delta.values()) - max(delta.values())
    return dict(result)


def authority(rows, stable):
    """One and the same selected action must pass all offsets for stability."""
    counts = Counter()
    for r in rows:
        flags = {k: all(v["award"]) if stable else v["award"][0]
                 for k, v in r["outcomes"].items()}
        early = flags["keep"] or flags["early"]
        late = flags["keep"] or flags["late"]
        counts.update(dict(keep_or_early=early, keep_or_late=late,
                           early_only=early and not late, late_only=late and not early,
                           early_only_save=early and not late and not flags["original"],
                           save=early and not flags["original"],
                           unavailable=flags["original"] and not early))
    return dict(counts)


def assess(rows):
    return dict(n=len(rows), first_earned=sum(r["index"][2] == 1 for r in rows),
                low=sum(r["low"] for r in rows), launches=len({r["launch"] for r in rows}),
                legal_ceiling=authority(rows, False), stable_ceiling=authority(rows, True),
                scores={k: summary(rows, k) for k in ROLES})


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    data = json.loads(path.read_bytes())
    assert all(digest(k) == v for k, v in data["pins"].items())
    return data


def report():
    paths = [ROOT / f"panel-{i}.json" for i in range(2)]
    panels = [read(path) for path in paths]
    forecasts = {(v["launch"], v["leg"]): v for v in read(FORECASTS)["rows"]}
    rows = []
    for i, panel in enumerate(panels):
        assert len(panel["rows"]) == (55, 30)[i]
        for r in panel["rows"]:
            v = forecasts.pop((r["launch"], r["index"][2]))
            assert v["panel"] == i and v["low"] == r["low"] and v["lead"] == r["lead"]
            r["choices"] = selections(v["predictions"])
            rows.append(r)
    assert not forecasts and len(rows) == 85
    a, b = [assess(panel["rows"]) for panel in panels]
    s = b["scores"]
    passed = (s["crop"]["legal"] >= s["original"]["legal"] + 2
              and all(s["crop"]["legal"] > s[k]["legal"] for k in ROLES if k != "crop")
              and s["crop"]["net_without_best"] > 0
              and s["crop"]["stable"] >= s["original"]["stable"]
              and a["scores"]["crop"]["legal"] >= a["scores"]["original"]["legal"])
    pins = {str(f.resolve().relative_to(Path.cwd())): digest(f)
            for f in [*paths, FORECASTS, Path(__file__), ROOT / "PROTOCOL.md"]}
    choices = [dict(index=r["index"], launch=r["launch"], choices=r["choices"]) for r in rows]
    return dict(A=a, B=b, combined=assess(rows), passed=passed, choices=choices,
                cpu=sum(p["cpu"] for p in panels), pins=pins)


if __name__ == "__main__":
    result = report()
    (ROOT / "results.json").write_text(json.dumps(result, separators=(",", ":")) + "\n")
    for name in ("A", "B", "combined"):
        print(name, result[name])
    print(result["passed"], result["cpu"])
