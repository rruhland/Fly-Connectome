"""CL2082. Post hoc error budget for transfer misses. Never used in a control."""
from pathlib import Path
import numpy as np

from . import rally_shift82_transfer as test
from .rally_shift82_transfer import ROOT, trial, motor

REPORT = ROOT/"misses.json"


def incoming(f, clock):
    v = np.asarray(f[3:])
    dt = clock/60.-f[2]
    a = np.array([0.,0.,-9.81])-.13*np.linalg.norm(v)*v
    return np.array([f[0], motor.PLANE, f[1]])+dt*(v+.5*dt*a)


def center(arm, shift, q):
    p = arm.pose(q)[0]
    unit = p[3:]*np.sign(p[4])
    return p[:3]+shift+.022*unit


def compare(arm, shift, row):
    sample = row["sample"]
    candidate = row["values"]["measured_carry"]
    code = row["codes"]["measured_carry"]
    f = sample["predicted"]
    later = sample["observed"]
    clock = motor.K+np.clip(60.*f[2]+code[10]-motor.K,7.,40.)
    curve = np.array(candidate["q"])
    assert not candidate["grades"][0]["hit"] and clock < len(curve)-1
    i = int(clock)
    q = curve[i]+(clock-i)*(curve[i+1]-curve[i])
    nominal = center(arm, shift, code[:5])
    delivered = center(arm, shift, q)
    target = incoming(f, clock)
    late = incoming(later, clock)
    components = dict(readout=target-nominal, flight=late-target,
                      execution=nominal-delivered)
    np.testing.assert_allclose(sum(components.values()), late-delivered, atol=1.e-12)
    magnitudes = {k:1000.*np.linalg.norm(v) for k,v in components.items()}
    return dict(panel=sample["panel"], index=sample["index"], clock=clock,
                high=later[1]>1.2, old_hit=sample["hit"], error=magnitudes,
                vertical_mm=1000.*(late-delivered)[2], goal=code[:5], achieved=q,
                total_mm=1000.*np.linalg.norm(late-delivered), observed=later,
                largest=max(magnitudes, key=magnitudes.get))


def stats(records):
    out = {}
    for name, g in (("all", records), ("high", [r for r in records if r["high"]]),
                    ("other", [r for r in records if not r["high"]])):
        out[name] = dict(n=len(g), vertical_mm=np.median([r["vertical_mm"] for r in g]),
                         largest={}, median={})
        for k in ("readout","flight","execution"):
            out[name]["largest"][k] = sum(r["largest"] == k for r in g)
            out[name]["median"][k] = np.median([r["error"][k] for r in g])
    return out


def analyze():
    files = {Path(__file__), test.TRANSFER, Path(test.__file__), Path(trial.__file__),
             Path(motor.__file__)}
    arm, shift, _ = trial.ingredients(files)
    data = test.verify(test.TRANSFER)
    records, wide = [], []
    for r in data["rows"]:
        if r["panel"] == "training":
            continue
        sample = r["sample"]
        alt = r["values"]["measured_carry"]
        grade = alt["grades"][0]
        if sample["branch"] == "rejoin" and not grade["hit"]:
            records.append(compare(arm, shift, r))
        if sample["branch"] == "wide" and (sample["won"] and not grade["win"]
                                           or alt["clearance"]["negative"]):
            original = r["values"]["archive"]["grades"][0]
            wide.append(dict(index=sample["index"], panel=sample["panel"],
                             estimate=sample["predicted"], old=sample["won"],
                             old_exit=original["exit"][2:5], new_exit=grade["exit"][2:5],
                             old_radius=original["exit"][8], new_radius=grade["exit"][8],
                             clearance=alt["clearance"]))
    summary = stats(records)
    print(summary)
    trial.save(REPORT, files, records=records, summary=summary, wide=wide)


if __name__ == "__main__":
    analyze()
