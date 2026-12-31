"""CL2045. Response, paired credit, conservative comparison and promotion rules."""
from collections import Counter
from pathlib import Path
from time import process_time
import json
import sys

import numpy as np

from . import rally_reuse_score as metrics, rival_reply45_bank as bank, rival_reply45_trial as trial
from .rival_reply45_trial import ROOT, DEVELOPMENT, LOCK, PLAN, RULES, checked, save, pins, motion

REPORT = ROOT/"summary.json"


def separation(events, key):
    return next((e for e in events if e.get("collider") == key and e["kind"] == "separation"), None)


def extract(record):
    """Labels are used by this offline judge only."""
    first, second, ask = record["first"], record["second"], record["request"]
    credited = int(first["near_landed"])
    continuation = int(bool(second and second["near_landed"]))
    assert credited+continuation == record["paid"]
    assert credited or second is None
    assert record["terminal"] or continuation
    assert record["cad_steps"] > 0
    assert len(record["obs"]) == len(record["action"]) == record["ticks"]
    rates = np.asarray(record["action"])
    assert np.max(abs(rates)) <= .8 and not np.any(rates[:, 5])
    closest = min([.025, *[v[0] for v in record["nearest"].values()]])
    assert bool(record["overlaps"]) == (closest < 0)
    result = dict(credit=record["paid"], current=credited, reply=int(second is not None),
          successor=continuation, fallback=int(second is not None and ask["selected_index"] != 0),
          hit1=int(first["near_contact"] is not None), hit2=int(bool(second and second["near_contact"])),
          stopped=bool(record["overlaps"]), cad_steps=record["cad_steps"], nearest=closest,
          request=ask["target"] if ask else None, active=record["ticks"])
    events = record["events"]
    leave = separation(events, "learner_racket")
    if credited:
        landing = next(e for e in events if e["kind"] == "legal_return" and e["side"] == 1)
        result.update(forward=leave["velocity"][1], rise=leave["velocity"][2],
                      lateral=leave["velocity"][0], depth=landing["ball"][1], land=landing["ball"][0])
    if second is None:
        return result
    inbound = separation(events, "rival_racket")
    launch, bounce = inbound["velocity"], second["near_bounce"]["ball"]
    result.update(width=bounce[0], length=-bounce[1], spin=float(np.linalg.norm(inbound["spin"])),
                  speed=float(np.linalg.norm(launch)), lateral_speed=abs(launch[0]),
                  ahead=ask["time_s"] < leave["time"], family=ask.get("family", "ordinary"),
                  lower=bool(ask.get("low", {}).get("selected")),
                  receive=record["cues"][1]["choice"]["f"] if len(record["cues"]) > 1 else None)
    paid = next((k for k, o in enumerate(record["obs"]) if o[0]), None)
    if paid is not None:
        visible = next((k for k, o in enumerate(record["obs"]) if k >= paid and o[1] and o[1][4] < -.85), None)
        if visible is not None:
            result["delay"] = visible-paid
    return result


def distribution(rows):
    included = [r for r in rows if r["reply"]]
    if not included:
        return None
    keys = ("width", "speed", "spin", "length", "delay", "lateral_speed", "forward",
            "rise", "lateral", "land", "depth")
    def quantile(key):
        x = [r[key] for r in included if key in r]
        return np.quantile(x, [.05, .5, .95]).tolist() if x else None
    values = {k: quantile(k) for k in keys}
    return dict(rms=float(np.sqrt(np.mean([r["width"]**2 for r in included]))), q=values,
                hanging=sum(r["current"] and r["forward"] < 2.70 and r["rise"] > 3.60 for r in rows),
                lower=sum(r["lower"] for r in included), preselected=sum(r["ahead"] for r in included),
                resolved=sum("delay" in r for r in included),
                sides=Counter("left" if r["width"] < 0 else "right" for r in included),
                families=Counter(r["family"] for r in included))


def paired(left, right):
    """Partition gains by unchanged challenge. These subsets do not select an arm."""
    groups = {"delivery_changed": [], "fallback": [], "same_requested": [], "other_request": []}
    for before, after in zip(left, right, strict=True):
        if not (before["reply"] and after["reply"]):
            key = "delivery_changed" if before["reply"] != after["reply"] else None
        elif before["fallback"] or after["fallback"]:
            key = "fallback"
        elif before["request"] == after["request"]:
            key = "same_requested"
        else:
            key = "other_request"
        if key is not None:
            groups[key].append(after["successor"]-before["successor"])
    return {k: dict(n=len(v), gain=v.count(1), loss=v.count(-1)) for k, v in groups.items()}


def potential(rows):
    """Post hoc ceiling among actual deliveries at a common primary request."""
    common = []
    for row in rows:
        base = row["actions"]["stock"]
        if not base["reply"] or base["fallback"]:
            continue
        options = [v for name, v in row["actions"].items() if name != "stock" and v["reply"]
                   and not v["fallback"] and not v["stopped"] and v["request"] == base["request"]]
        if options:
            values = [v["successor"] for v in options]
            common.append((base["successor"], min(values), max(values)))
    return dict(opportunities=len(common), possible_saves=sum(not b and x for b, m, x in common),
                any_loss=sum(b and not m for b, m, x in common),
                all_changed_lose=sum(b and not x for b, m, x in common))


def compare(rows, role, reference="stock"):
    left = [r["actions"][reference] for r in rows]
    right = [r["actions"][role] for r in rows]
    matched = [(a, b) for a, b in zip(left, right, strict=True) if a["reply"] and b["reply"]]
    displacement = [[float(np.linalg.norm(np.subtract(a["receive"][:2], b["receive"][:2]))),
                    b["receive"][2]-a["receive"][2]] for a, b in matched
                    if a["receive"] is not None and b["receive"] is not None]
    paired_forecasts = [(a, b) for a, b in matched if a["request"] == b["request"]
                        and not a["fallback"] and not b["fallback"]]
    pace = {}
    for key in ("forward", "rise", "depth", "speed", "spin", "width", "length"):
        diffs = [b[key]-a[key] for a, b in paired_forecasts]
        if diffs:
            pace[key] = dict(mean=float(np.mean(diffs)), median_absolute=float(np.median(np.abs(diffs))))
    pressure = distribution(right)
    stock = distribution(left)
    def total(data, key):
        return sum(r[key] for r in data)
    counts = {k: total(right, k) for k in ("credit", "current", "reply", "successor", "fallback",
                                            "hit1", "hit2", "stopped", "cad_steps", "active")}
    keys = ("current", "successor", "credit")
    shifts = np.array([[b[k]-a[k] for k in keys] for a, b in zip(left, right, strict=True)], int)
    ids = sorted({r["index"][0] for r in rows})
    groups = np.array([sum(shifts[i] for i, r in enumerate(rows) if r["index"][0] == j) for j in ids])
    delta = groups.sum(0)
    kept = delta-np.maximum(0, groups.max(0))
    secure = bool(pressure and stock and pressure["rms"] >= .80*stock["rms"]
                  and pressure["q"]["speed"][1] >= .90*stock["q"]["speed"][1]
                  and pressure["q"]["spin"][1] >= .75*stock["q"]["spin"][1])
    gate = bool(secure and np.all(shifts[:, 0] >= 0) and not counts["stopped"]
                and counts["reply"] >= total(left, "reply") and counts["fallback"] <= total(left, "fallback"))
    changed = [dict(index=r["index"], delta=d.tolist()) for r, d in zip(rows, shifts, strict=True) if d.any()]
    return dict(eligible=gate, pressure_ok=secure, totals=counts, net=delta.tolist(),
                attribution=paired(left, right), primary_response=pace,
                after_best=kept.tolist(), exposure_gains=(shifts > 0).sum(0).tolist(),
                exposure_losses=(shifts < 0).sum(0).tolist(),
                by_game={str(i): v.tolist() for i, v in zip(ids, groups, strict=True)},
                games_gained=(groups > 0).sum(0).tolist(), games_lost=(groups < 0).sum(0).tolist(),
                low_clearance=min(x["nearest"] for x in right), pressure=pressure, matched=len(matched),
                matched_targets=sum(a["request"] == b["request"] for a, b in matched),
                paired_successor=sum(b["successor"]-a["successor"] for a, b in matched),
                changed=changed, measured_cues=len(displacement),
                median_cue_change=np.median(displacement, axis=0).tolist() if displacement else None)


def choose(comparisons, model):
    def rank(key):
        r, x = comparisons[key], model["actions"][key]
        return (r["net"][2], key == "stock", -r["exposure_losses"][1],
                6*x["won"]+2*x["stable"]-x["slip"], -x["id"])
    eligible = [k for k, r in comparisons.items() if r["eligible"]]
    return max(eligible, key=rank) if eligible else "stock"


def leave_games(rows, model):
    """The physical screen is shared. Omit the named game only from later credit."""
    names = list(model["actions"])
    rows_out, labels = [], {}
    for game in sorted({r["index"][0] for r in rows}):
        kept = [r for r in rows if r["index"][0] != game]
        winner = choose({k: compare(kept, k) for k in names}, model)
        labels[str(game)] = winner
        for row in rows:
            if row["index"][0] == game:
                old = row["actions"]
                rows_out.append(dict(index=row["index"], actions={"stock": old["stock"], "held": old[winner]}))
    return dict(choices=labels, report=compare(rows_out, "held"))


def projected(rows, model, panel, selected=None):
    names = rows[0]["actions"].keys()
    results = {k: compare(rows, k) for k in names}
    if selected is None:
        assert panel == "earlier"
        selected = choose(results, model)
    result = results[selected]
    baseline = model["immediate"]
    contrast = compare(rows, selected, baseline)
    positive = min(result["after_best"][1:]) > 0
    advance = bool(result["eligible"] and positive and contrast["net"][2] > 0)
    return dict(results=results, selected=selected, immediate=baseline, vs_immediate=contrast,
                eligible_for_next=advance,
                cross=leave_games(rows, model) if panel == "earlier" else None)


def roster(panel, files, limit=24):
    items, cost = [], 0.
    choices = trial.schedule(panel, files)
    roles = list(choices)
    from . import rally_rebuild_teacher as equipment
    files.update([Path(equipment.__file__), equipment.CUTS])
    step = np.asarray(equipment.read(equipment.CUTS)["limits"][0])
    matched = {k: [] for k in roles}
    through = {k: [] for k in roles}
    for i in range(limit):
        data = checked(trial.output(panel, i), files)
        assert data["actions"] == roles and i == data["game"]
        cost += data["cpu"]
        game = trial.branch.GAME.read(trial.branch.source.ARCHIVE/f"{panel}-{i}.json.gz")["game"]
        for row in data["rows"]:
            index = row["index"]
            assert index[0] == i and list(row["results"]) == roles
            base = row["results"]["stock"]
            origin = sum(len(p["obs"]) for p in game["points"][:index[1]])
            t = base["cues"][0]["tick"]-origin
            point = game["points"][index[1]]
            assert point["actions"][t:t+base["ticks"]] == base["action"]
            assert point["obs"][t:t+base["ticks"]] == base["obs"]
            actions = {}
            end = 46
            for role, record in row["results"].items():
                assert record["obs"][0] == base["obs"][0]
                assert record["cues"][0]["choice"]["f"] == base["cues"][0]["choice"]["f"]
                if hit := record["first"]["near_contact"]:
                    end = min(end, hit["step"]-t)
                actions[role] = extract(record)
            assert 6 < end <= 46
            for role, record in row["results"].items():
                commanded = np.asarray(record["action"])[:end, :5]
                expected = np.asarray(base["action"])[:end, :5]
                if role != "stock":
                    forecast = record["cues"][0]["choice"]["f"]
                    expected = np.clip(expected+motion.rates(forecast, choices[role], step)[:end], -.8, .8)
                delta = np.flatnonzero(np.max(abs(commanded-expected), axis=1) > 1.e-8)
                actions[role]["first_revised_request"] = int(delta[0]) if len(delta) else None
                actions[role]["first_changed_packet"] = next((k for k in range(end)
                                   if record["obs"][k][1] != base["obs"][k][1]), None)
                matched[role].append(dict(obs=record["obs"][:end], actions=record["action"][:end-1]))
                through[role].append(dict(obs=record["obs"], actions=record["action"][:-1]))
            items.append(dict(index=index, branch=row["branch"], actions=actions))
    costs = {k: dict(approach=metrics.motion([dict(points=matched[k])]),
                     through=metrics.motion([dict(points=through[k])])) for k in roles}
    return items, costs, cost


def analyze(panel, model, files, selected):
    rows, costs, seconds = roster(panel, files)
    proof = checked(ROOT/f"reissue-{panel}.json", files)
    assert proof["approaches"] == len(rows)
    report = projected(rows, model, panel, selected)
    for name, detail in report["results"].items():
        assert detail["totals"]["active"] == proof["commands"][name]
    return dict(approaches=len(rows), **report, motion=costs, cpu=seconds+proof["cpu"],
                post_hoc=potential(rows),
                commands=proof["commands"], rows=rows)


def report(final):
    files = {Path(__file__), Path(metrics.__file__), Path(metrics.job.__file__)}
    meta = checked(bank.META, files)
    model = checked(bank.BANK, files)
    with np.load(bank.PRACTICE) as d:
        assert all(model[k] == v for k, v in bank.choose(d).items())
    earlier = analyze("earlier", model, files, None)
    cost = meta["cpu"]+model["cpu"]+earlier["cpu"]
    panels = dict(earlier=earlier)
    if final:
        dev = checked(DEVELOPMENT, files)
        assert earlier == dev["panels"]["earlier"]
        if earlier["eligible_for_next"]:
            checked(LOCK, files)
            later = analyze("next", model, files, earlier["selected"])
            panels["next"] = later
            cost += later["cpu"]
        else:
            assert not LOCK.exists() and not list(ROOT.glob("next-*.json.gz"))
    return dict(panels=panels, eligible_for_next=earlier["eligible_for_next"],
                advance="next" in panels and panels["next"]["eligible_for_next"],
                selected=earlier["selected"], immediate=model["immediate"], checks=meta["checks"],
                cpu=cost+process_time(), pins=pins(files))


def lock():
    files = {Path(__file__)}
    dev = checked(DEVELOPMENT, files)
    if not dev["eligible_for_next"]:
        raise ValueError("No movement passed earlier reactive acquisition")
    names = ["stock", dev["immediate"], dev["selected"]]
    assert len(set(names)) == len(names)
    save(LOCK, dict(actions=names, target="CL2017 next, all committed high front and rear",
                    pins=pins(files)))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "lock":
        lock()
    else:
        assert mode in ("development", "summary")
        data = report(mode == "summary")
        save(REPORT if mode == "summary" else DEVELOPMENT, data)
        for name, panel in data["panels"].items():
            print(name, panel["selected"], panel["immediate"], panel["eligible_for_next"])
            for action, effects in panel["results"].items():
                print(action, effects["net"], effects["after_best"], effects["eligible"])
        print(data["advance"], data["cpu"])
