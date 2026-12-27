"""CL1811 replay, coverage and movement checks, without simulator initialization."""
import json
from pathlib import Path

import numpy as np

from . import contact_rethink_side as side, contact_rethink_direct as direct
from . import table_horizon_score as metrics
from .contact_rethink_side import source, cpu, teacher, model

OUT = model.ROOT / "results.json"
PLOT = model.ROOT / "contacts.svg"


def change(rows, j):
    scores = np.asarray([r["wins"] for r in rows], bool)
    hits = np.asarray([r["hits"][0] for r in rows], bool)
    result = dict(n=len(rows), hit=int(hits[:, j].sum()))
    for field, offered in (("legal", scores[:, 0]), ("stable", scores.all(1))):
        b = offered[:, 0]
        gained = np.flatnonzero(offered[:, j] & ~b)
        lost = np.flatnonzero(b & ~offered[:, j])
        result[field] = dict(total=int(offered[:, j].sum()),
                             gained=[rows[i]["k"] for i in gained], lost=[rows[i]["k"] for i in lost])
    return result


def compare(survey, sample, roles):
    changed = {r["k"]: r for r in sample}
    assert len(changed) == len(sample)
    rows = []
    for k, b in enumerate(survey):
        d = changed.get(k)
        if d is None:
            d = dict(k=k, panel=b["panel"], game=b["game"],
                     wins=[[w[2]]*len(roles) for w in b["wins"]], hits=[[b["hit"][2]]*len(roles)])
        assert [w[0] for w in d["wins"]] == [w[2] for w in b["wins"]]
        rows.append(d)
    groups = dict(all=rows, active=sample)
    for panel in (914, 1102):
        part = [r for r in rows if r["panel"] == panel]
        assert min(r["game"] for r in part) == 0
        groups[str(panel)] = part
        groups[f"first6_{panel}"] = [r for r in part if r["game"] < 6]
    out = {key: {role: change(part, j) for j, role in enumerate(roles)} for key, part in groups.items()}
    out["motion"] = {}
    for j, role in enumerate(roles):
        paths = []
        for r in sample:
            m = min(r["steps"])
            paths.append(dict(q=np.array(r["q"][j][:m]), u=np.array(r["tape"][j][:m-1])))
        out["motion"][role] = metrics.motion(paths)
    return out


def geometry(sample, actual=None):
    result = {}
    for i, role in enumerate(model.ROLES):
        hit = [r for r in sample if r["hits"][0][i]]
        exits = [r["exit"][i] for r in hit if r["exit"][i][1] == 1.]
        detail = change(sample, i)
        detail.update(exit_count=len(exits), forward=sum(e[3] > 0. for e in exits),
                      down_forward=sum(e[3] > 0. and e[4] < 0. for e in exits),
                      rim=sum(e[8] > .070 for e in exits))
        if i >= 2 and hit:
            position, posture, speed = [], [], []
            for r in hit:
                fit = r["fit"][role]
                approach, departure = r["approach"][i], r["exit"][i]
                dt = 60.*(approach[0]-1./480)-r["lead"]-fit["time"]
                # Approach stores post-step ball position but pre-step blade center.
                # Only diagnose errors here, never train the optical teacher with them.
                pose = np.array(fit["q"])+dt*np.array(fit["dq"])
                posture.append(np.abs(approach[10:15]-pose))
                point = np.array(fit["ball"])+dt/60*np.array(fit["incoming"])
                true = actual[r["k"]][role]["rounds"][0]["pre"][0][:3] if actual else approach[1:4]
                position.append(np.linalg.norm(true-point))
                if departure[1]:
                    speed.append(np.linalg.norm(np.subtract(fit["bounce"], departure[2:5])))
            detail.update(median_abs_q=np.median(posture, axis=0).tolist(),
                          median_ball_m=float(np.median(position)),
                          median_exit_mps=float(np.median(speed)) if speed else None)
        result[role] = detail
    return result


def incoming(samples):
    pre = np.array([r["pre"] for r in samples], float)
    ap = np.array([r["approach"] for r in samples], float)
    # Fixed y of the original pre-impact report, short linear extrapolation only.
    dt = (pre[20, 1]-pre[:, 1])/pre[:, 4]
    valid = np.isfinite(dt) & (abs(dt) <= .05)
    z = pre[valid, 2]+dt[valid]*pre[valid, 5]
    rel = pre[:, :3]-ap[:, 4:7]
    axis = ap[:, 7:10]
    axial = model.dot(axis, rel)
    projected = rel-axis*axial
    point = np.clip(axial, -.006, .006)*axis+np.minimum(1., .076/np.maximum(
        1.e-10, np.linalg.norm(projected, axis=1, keepdims=True)))*projected
    actual = model.unit(rel-point)
    desired = model.unit(teacher.target(pre[:, :3])-.9*pre[:, 3:6])
    angle = np.degrees(np.arccos(np.clip(model.dot(actual, desired), -1., 1.)))[:, 0]
    return dict(n=int(valid.sum()), max_ms=float(1.e3*max(abs(dt[valid]))),
                span_mm=float(1.e3*np.ptp(z)), z_mm=(1.e3*(z-pre[20, 2])).tolist(),
                axial_mm=(1.e3*axial[:, 0]).tolist(), sidewall=int((abs(axial) <= .006).sum()),
                radius_mm=float(samples[20]["exit"][8]*1.e3),
                nominal_angle_deg=float(angle[20]), angle_deg=angle.tolist())


def verify_fit(role, result, base, lead, time, limits):
    """Reconstruct all nominal local proposals and final selection from recorded measurements."""
    center = np.zeros(10)
    seen, ranked = set(), []
    for i, (scale, row) in enumerate(zip(teacher.SCALES, result["rounds"], strict=True)):
        x = center+scale*teacher.AXES
        np.testing.assert_array_equal(x, row["x"])
        tape = teacher.tapes(base, x, lead, time, limits)
        assert np.max(abs(tape)) <= .8 and (tape[:, :lead] == base[:lead]).all()
        a, p, v, land = (np.array(row[k], float) for k in ("approach", "pre", "exit", "landing"))
        hit, win = np.asarray(row["hit"]), np.asarray(row["win"])
        assert (hit == (a[:, 18] == 1.)).all() and (hit | ~win).all()
        err = side.residual("rim", a, p) if role == "wall" else teacher.residual(role, a, p)
        center, rank = teacher.choose(x, err, hit, win, v[:, 2:5], land, scale)
        np.testing.assert_array_equal(rank, row["rank"])
        for j, u in enumerate(tape):
            sig = u.tobytes()
            if sig not in seen and win[j]:
                ranked.append((rank[j], i, j, u))
            seen.add(sig)
    assert result["unique"] == len(seen)
    ordered = sorted(ranked, key=lambda r: r[:3])[:16]
    assert [[i, j] for _, i, j, _ in ordered] == [r["index"] for r in result["checks"]]
    if ordered:
        best = next((j for j, r in enumerate(result["checks"]) if all(r["wins"])), 0)
        assert result["choice"] == best
        np.testing.assert_array_equal(result["tape"], ordered[best][-1])
        assert result["grid"][20] and [result["grid"][k] for k in (0, -1)] == result["checks"][best]["wins"]
    return len(ranked)


def teaching(pilot, search, wall, limits):
    evidence = {}
    grids = []
    for role in ("face", "rim", "wall"):
        result = dict(trials=0, unique=0, contacts=0, wins=0, unique_wins=0,
                      three=0, grid_total=0, hit_cases=[], saved=[], stable=[], full=[], checks=0)
        for original, later in zip(search["rows"], wall["rows"], strict=True):
            k = original["k"]
            assert later["k"] == k
            r = pilot[k]
            if role == "wall":
                d, fit, base = later["wall"], later["fit"], later["pilot"]
            else:
                d, fit, base = original[role], r["fit"][role], r["tape"][model.ROLES.index(role)]
            unique_wins = verify_fit(role, d, np.asarray(base), r["lead"], fit["time"],
                                     np.asarray(limits))
            hits = sum(sum(row["hit"]) for row in d["rounds"])
            wins = sum(sum(row["win"]) for row in d["rounds"])
            stable = sum(all(c["wins"]) for c in d["checks"])
            result["checks"] += len(d["checks"])
            result["contacts"] += hits
            result["wins"] += wins
            result["unique_wins"] += unique_wins
            result["three"] += stable
            result["trials"] += sum(len(row["win"]) for row in d["rounds"])
            result["unique"] += d["unique"]
            if hits:
                result["hit_cases"].append(k)
            if stable:
                result["stable"].append(k)
            if wins:
                result["saved"].append(k)
                result["grid_total"] += sum(d["grid"])
                if all(d["grid"]):
                    result["full"].append(k)
                grids.append(dict(k=k, id=r["id"], leg=r["leg"], role=role,
                                  wins=d["grid"], hits=d["grid_hits"], nominal_wins=wins,
                                  **incoming(later[role+"_grid"])))
        evidence[role] = result
    return dict(stats=evidence, grids=grids)


def actions(survey, pilot, raw):
    np.testing.assert_array_equal(raw["options"], direct.options())
    rows = raw["rows"]
    bank = source.bank()
    result = []
    assert {r["k"] for r in rows} == {k for k, p in pilot.items() if p["f"][1] > 1.2}
    for r in rows:
        k = r["k"]
        p = pilot[k]
        lessons = [z for z in rows if z["panel"] != r["panel"]]
        assert lessons and all(z["id"] != r["id"] for z in lessons)
        practice = direct.train(lessons)
        f = np.asarray(r["f"])
        choices = [direct.choose(practice, f, role) for role in direct.ROLES]
        assert r["chosen"] == choices
        t = direct.clock(bank, f)
        assert t == r["time"]
        batch = direct.commands(np.array(p["tape"][0]), p["lead"], f, t, np.asarray(raw["limits"]), choices)
        d = r["test"]
        idx = r["idx"]
        for i, j in enumerate(idx):
            assert (batch[i, :p["lead"]] == np.array(p["tape"][0])[:p["lead"]]).all()
            np.testing.assert_array_equal(batch[i], d["tape"][j])
            for key in ("wins", "hits"):
                assert [w[j] for w in d[key]] == [w[choices[i]] for w in r[key]]
        result.append(dict(k=k, game=r["game"], panel=r["panel"],
                           **{key: [d[key][j] for j in idx] for key in ("steps", "q", "tape")},
                           **{key: np.array(d[key])[:, idx].tolist() for key in ("wins", "hits")}))
    report = compare(survey, result, direct.ROLES)
    report["decisions"] = {role: [r["chosen"][i] for r in rows] for i, role in enumerate(direct.ROLES)}
    report["changed_grids"] = {r["k"]: list(map(sum, r["grid"])) for r in rows if "grid" in r}
    report["any_stable"] = [r["k"] for r in rows if np.asarray(r["wins"]).all(0).any()]
    return report


def figure(grids):
    """Incoming ball height at a fixed depth and legal outcome per repeated stroke."""
    height = 120+len(grids)*104
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 860 {height}">',
           '<style>text{font:13px sans-serif;fill:#13304c}.title{font:600 19px sans-serif}</style>',
           '<rect width="100%" height="100%" fill="#fafafa"/>',
           '<text class="title" x="20" y="29">A 2 mm initial range became about 20–24 mm at the paddle</text>',
           '<text x="20" y="53">Each dot shows incoming height relative to nominal at one depth. Blue marks a legal return.</text>']
    for i, r in enumerate(grids):
        y = 118+104*i
        svg.extend((f'<text x="20" y="{y-18}">{r["id"]} · leg {r["leg"]}</text>',
                    f'<text x="20" y="{y}">{r["role"].capitalize()}  {sum(r["wins"])} / 41</text>',
                    f'<text x="20" y="{y+18}">Span {r["span_mm"]:.1f} mm</text>'))
        for u in (-10, 0, 10):
            v = y-u*2.7
            svg.extend((f'<path stroke="#dae1e9" d="M195 {v}h640"/>',
                        f'<text x="145" y="{v+4}">{u} mm</text>'))
        svg.append(f'<path stroke="#9daabb" stroke-dasharray="3 3" d="M515 {y-43}v81"/>')
        assert r["n"] == 41
        for j, (win, z) in enumerate(zip(r["wins"], r["z_mm"], strict=True)):
            color = "#086386" if win else "#d2a05c"
            svg.append(f'<circle cx="{195+16*j}" cy="{y-z*2.7:.2f}" r="5" fill="{color}"/>')
    svg.extend((f'<text x="180" y="{height-27}">−1 mm</text>',
                f'<text x="417" y="{height-27}">Initial shift from nominal</text>',
                f'<text x="789" y="{height-27}">+1 mm</text>', '</svg>'))
    return "\n".join(svg)+"\n"


def pilot_report(raw, survey, search, wall):
    rows = raw["rows"]
    zero = set(raw["zero"])
    assert len(rows) == 71 and len(zero) == 15
    assert {r["k"] for r in search["rows"]} == zero
    assert {r["k"] for r in wall["rows"]} == zero
    assert len(survey) == 228
    report = compare(survey, rows, model.ROLES)
    report["subsets"] = dict(zero=geometry([r for r in rows if r["k"] in zero],
                                          {r["k"]: r for r in search["rows"]}),
                             prior_win=geometry([r for r in rows if r["wins"][0][0]]),
                             prior_loss=geometry([r for r in rows if not r["wins"][0][0]]))
    pilot = {r["k"]: r for r in rows}
    return report, teaching(pilot, search, wall, raw["limits"])


def main():
    if OUT.exists() or PLOT.exists():
        raise FileExistsError(OUT)
    sources = (model.OUT, teacher.OUT, side.OUT, direct.OUT)
    raw, search, wall, control = data = list(map(source.read, sources))
    assert source.digest(side.OUT) == "a28e09967c3b77cce475870ca9af1a614fc56008900fc769cd6811088a113c10"
    files = set(sources) | {Path(__file__), Path(metrics.__file__)}
    for archive in data:
        assert all(source.digest(k) == v for k, v in archive["pins"].items())
    survey = source.read(source.TEST)["rows"]
    pilot, taught = pilot_report(raw, survey, search, wall)
    player = actions(survey, {r["k"]: r for r in raw["rows"]}, control)
    with PLOT.open("x") as stream:
        stream.write(figure(taught["grids"]))
    result = dict(pilot=pilot, taught=taught, direct=player, pins=source.pins(files | {PLOT}),
                  costs=[d["cpu"] for d in data], cpu=cpu())
    with OUT.open("x") as stream:
        json.dump(result, stream, separators=(",", ":"), allow_nan=False)
        stream.write("\n")
    print("complete", result["costs"], cpu())


if __name__ == "__main__":
    main()
