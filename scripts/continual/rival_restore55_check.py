"""CL2055 separate exploratory check of the fixed withdrawal comparator."""
from pathlib import Path
import sys
import numpy as np

from . import rival_restore55_return as arm
from . import rival_restore55_natural as ordinary, rival_restore55_report as report
from . import rival_floor_shadow as shadow
from .rival_restore55_data import checked, ROOT, archive, ARCHIVE

PLAN = ROOT/"TRANSFER.md"
CARRY = ROOT.parent/"cl2028_rival_fresh"
ROLES = ("stock", "simple")


class Stream:
    def __init__(self, base, policy):
        self.base, self.policy = base, policy

    def __call__(self, k, q, ref):
        u = self.base(k, q, ref)
        return self.policy.step(u, ref, np.zeros(5)) if k < 46 else u


def evaluate(match, panel, files):
    earlier = {}
    if panel != "carry":
        data = checked(ordinary.PATHS[panel], files)
        earlier = {tuple(r["index"]):r for r in data["rows"]}
    rows, other = [], []
    memory = archive.Ordinary()
    folder = CARRY if panel == "carry" else ARCHIVE
    with match.native(files) as court:
        for (_, _, cut), p, t, m, _ in archive.cases(match, folder, panel, files):
            index = [m["i"], m["p"], m["j"]]
            row = earlier.pop(tuple(index), None)
            b = m["trial"] or {}
            name = b.get("branch", "wait") if m["j"] else "opening"
            memory.home = np.array(p["obs"][0][3][:5])
            policy = arm.begin(name, b.get("trigger"), court.limits, memory.home)
            award = p["placements"]["delivered"][m["j"]]
            if policy is None:
                other.append(dict(index=index, branch=name, win=award["near_landed"],
                           gap=float(abs(memory.home-cut["ref"][:5]).max()) if name=="wait" else None))
                continue
            n = match.check_start(p, m, t)
            assert n > 4
            if panel == "carry":
                rev = m["r"]["revision"]
                f = np.array(m["r"]["choice"]["f"])
                track = p["obs"][t:t+5]
                def base(role):
                    return ordinary.Ordinary(memory, None, f, role, track, court.limits, name,
                                             rev["gain"], rev["length"])
                result = court.run(cut, dict(stock=base("stock"), simple=Stream(base("simple"), policy)))
            else:
                # Use the archived pair only after reconstructing the public command stream.
                result = {k: row["results"][k] for k in ROLES}
                rev = m["r"]["revision"]
                f = np.array(m["r"]["choice"]["f"])
                stream = ordinary.Ordinary(memory, None, f, "simple", p["obs"][t:t+5],
                                            court.limits, name, rev["gain"], rev["length"])
                simple = result["simple"]
                ref = cut["ref"][:5]
                for k in range(min(46, len(simple["q"]))):
                    u = policy.step(stream(k, None, None), ref, np.zeros(5))
                    np.testing.assert_allclose(u, simple["tape"][k], rtol=0., atol=1.e-8)
                    ref = np.clip(ref+court.limits[0]*u, *court.limits[1:])
            stock = result["stock"]
            g = stock["grades"][0]
            assert (g["hit"], g["win"]) == (bool(award["near_contact"]), award["near_landed"])
            count = min(n, len(stock["q"]))
            np.testing.assert_allclose(np.array(p["actions"][t:t+count])[:, :5], stock["tape"][:count],
                                       rtol=0., atol=1.e-8)
            np.testing.assert_allclose([o[2][:5] for o in p["obs"][t:t+count]], stock["q"][:count],
                                       rtol=0., atol=1.e-7)
            shadow.measure(court, cut, result, n)
            rows.append(dict(index=index, branch=name, results=result, count=count))
            if len(rows) in (1, 3) or len(rows)%12 == 0:
                print(panel, len(rows), [sum(r["results"][k]["grades"][0]["win"] for r in rows)
                           for k in ROLES], round(match.env.cpu(), 2), flush=True)
        assert not earlier
        match.store(ROOT/f"compare-{panel}.json.gz", files, rows=rows, other=other, checks=court.checks)


def run(panel):
    from . import rival_symmetry_match as match
    sys.setrecursionlimit(7800)
    files = {PLAN, Path(__file__), Path(arm.__file__), Path(shadow.__file__), Path(match.__file__),
             Path(match.witness.__file__)}
    checked(report.REPORT, files)
    ordinary.paths(files)
    evaluate(match, panel, files)


if __name__ == "__main__":
    run(sys.argv[1])
