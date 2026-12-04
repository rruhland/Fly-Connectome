"""Veto previous-plan search roots, but keep nominal search and physical output leases."""
from argparse import ArgumentParser
from collections import Counter
from inspect import getsource
from pathlib import Path
from textwrap import dedent
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt476_teacher_capacity as teacher, tt478_short_footwork as partner
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt258_matched_receives import arrival
from .tt_rally_credit import rally_outcomes


ROOT = Path("artifacts/tt500_warm_root")
PLAN = ROOT / "protocol.json"
INDICES = (1, 9, 2, 3)
CAP = 6
CPU_S = 160.
MP = teacher.MP
STOCK = MP.MPC.search
OLD = '''    if self.best is not None and tick - self.tick < HORIZON - 1:
        goals.append(tail(self.best[tick - self.tick:], HORIZON))
        source.append("warm")
    for seq, online in self.priors.priors(x, q, reference, 4 if guarded else 7):
'''
NEW = '''    prior_count = 4 if guarded else 7
    has_slot = self.best is not None and tick - self.tick < HORIZON - 1
    fresh = self.priors.priors(x, q, reference, prior_count + int(has_slot))
    if has_slot:
        if len(fresh) > prior_count:
            goal, online = fresh[prior_count]
            kind = "credited_tt500" if online else "demo_tt500"
        else:
            goal, kind = goals[0].copy(), "field_tt500"
        goals.append(goal)
        source.append(kind)
        self.tt500_replacements.append((tick, kind))
    for seq, online in fresh[:prior_count]:
'''


def edited_search(stock=STOCK):
    """Compile two checked edits in a copy, leaving imported policy files unchanged."""
    text = dedent(getsource(stock))
    old_rank = '1 if source[1:2] == ["warm"] else 0'
    new_rank = '1 if has_slot else 0'
    if text.count(OLD) != 1 or text.count(old_rank) != 1:
        raise ValueError("Unreviewed stock search body")
    compiled = compile(text.replace(OLD, NEW).replace(old_rank, new_rank),
                       str(Path(__file__)) + ":edited-elastic", "exec")
    functions = {}
    exec(compiled, stock.__globals__, functions)
    return functions["search"]


def seal():
    if PLAN.exists():
        p = _read(PLAN)
        if any(_hash(Path(f)) != h for f, h in p["pins"].items()):
            raise ValueError("Changed sealed source")
        return p
    source = teacher.seal()
    cases = [source["assessment"][i] for i in INDICES]
    files = [Path(__file__), Path(partner.__file__), teacher.PLAN, Path(MP.__file__),
             ROOT.parent / "tt478_short_footwork/qualification-results.json",
             ROOT.parent / "tt478_short_footwork/rich-teacher-11820-native.json",
             ROOT.parent / "tt481_baseline_streaks/qualified-teacher-112.json"]
    files += [teacher.ROOT / "teacher" / f"{i:03d}.json.gz" for i in INDICES]
    ready = source["ready"]
    p = dict(schema="tt500_warm_root_v1", cards=cases, ready=ready,
             shots={str(c["id"]): source["shots"][str(c["id"])] for c in cases},
             answered_cap=CAP, campaign_cpu_cap_s=CPU_S,
             roster="Two exact prior TT478 issued-command witnesses (lateral 11820 and compact 8524), "
                    "plus fixed original TT476 indices 2 and 3 (one of each width). Existing measured "
                    "releases for teaching-capacity diagnosis, not a new rate cohort.",
             intervention="Replace the warm root only when admissible inside the original search. "
                          "Use the eighth distinct earned prior (the ordinary seven are unchanged), "
                          "or a copy of the constant raw-field root if none. Keep insertion index and "
                          "explicit long-screen slot, allowed main budget 28, ranks, optional refinements, "
                          "uncertainty screens, write cadence, and five-clock issued lease. Final played "
                          "offers can differ after the first changed actual physical action.",
             stop="Natural referee endpoint or after sixth powered answer, whichever first. Every "
                  "completed branch saved before moving on. The sum of native session CPU is capped "
                  "between clocks; any unfinished record is explicitly censored. No close-score late tuning.",
             pins={str(f): _hash(f) for f in files})
    ROOT.mkdir(parents=True, exist_ok=True)
    _write(PLAN, p)
    return p


def role(c, p, treatment, deadline):
    a, (cam, rig, stride, lo, hi) = teacher.motor.WORLD[0]
    m = teacher.TEACHER
    if m.variant != "elastic" or m.budget != 28 or not m.continuation:
        raise ValueError("The reviewed exact stock teacher did not initialize")
    m.serial = teacher.SERIAL + c["index"]
    m.tt500_replacements = []
    state = dict(censor=None, far_legal=0, clocks=0)
    snapshot, far, screens = [], [], []
    old_step, old_exchange, old_trial = m.step, a.exchange, m.trial

    def exchange(u, v):
        obs, scores, done, capped, info = old_exchange(u, v)
        state["clocks"] += 1
        state["far_legal"] += sum(e["kind"] == "legal_return" and e["side"] == -1
                                  for e in info["events"])
        if not done and not capped:
            if state["far_legal"] == p["answered_cap"] + 1:
                state["censor"] = "sixth_answer"
            elif process_time() >= deadline:
                state["censor"] = "campaign_cpu"
        return obs, scores, done, capped or state["censor"] is not None, info

    def step(tick, eye, x, q, ref, base):
        result = old_step(tick, eye, x, q, ref, base)
        snapshot.append(dict(t=tick, x=None if x is None else x.tolist(), q=q.tolist(),
                             ref=ref.tolist(), desired=result.tolist()))
        return result

    def trial(goals, *, long=False, traces=False):
        screens.append((state["clocks"], "prior" if traces else "long" if long else "short",
                        len(goals)))
        return old_trial(goals, long=long, traces=traces)

    launch = p["shots"][str(c["id"])]
    start = process_time()
    search = edited_search() if treatment else STOCK
    with (patch.object(MP.MPC, "search", search),
          patch.object(m, "step", step), patch.object(m, "trial", trial),
          patch.object(a, "exchange", exchange), partner.enabled(far),
          patch.object(teacher.motor.C.core, "draw", teacher.motor.draw)):
        row = MP.play(a, cam, rig, stride, lo, hi, np.asarray(p["ready"]), c, launch,
                      teacher.RAW, m, teacher.G.COURSE.OPTIC, "frozen", 2**31-1)
    events, actions, placements = row["events"], row["actions"], row["placements"]
    if row["memory"]["before"] != row["memory"]["after"] or placements["card"] != c:
        raise ValueError("Changed teacher memory or physical start")
    if any(z["target"] != list(teacher.motor.draw(c, z["leg"])) for z in placements["requested"]):
        raise ValueError("The far target drawing law changed")
    for z, u in zip(snapshot, actions, strict=True):
        sent = np.clip((np.clip(z["desired"], lo, hi) - z["ref"]) / stride, -.8, .8)
        if not np.array_equal(sent, u):
            raise ValueError("Desired-reference trace does not reproduce the issued action")
    offers = rally_outcomes(events)
    legal, answered = (sum(r[k] for r in offers) for k in ("legal", "powered"))
    if (legal != row["score"]["learner"] or len(offers) != len(placements["delivered"])
            or len(offers) != state["far_legal"]):
        raise ValueError("Native and public scoring disagree")
    official = next((e for e in reversed(events) if e["kind"] in ("point", "let", "timeout")), None)
    if state["censor"] == "sixth_answer" and (legal != CAP or answered != CAP or official):
        raise ValueError("Reported censor did not follow the predeclared answer count")
    if official is None and state["censor"] is None:
        raise ValueError("Stopped without a referee award or explicit study censor")
    if any(row[2] != 28 for row in screens if row[1] == "short" and row[2] != 12):
        raise ValueError("Main short search lost its fixed cardinality")
    repl = dict(m.tt500_replacements)
    if treatment and any((s.get("chosen") or "").startswith("warm") for s in row["searches"]):
        raise ValueError("A previous-plan-derived root survived the treatment")
    data = dict(id=c["id"], width=c["exposure"], treatment=treatment, cpu_s=process_time()-start,
                clocks=len(actions), legal=legal, answered=answered, offers=len(offers),
                terminal=official, censor=state["censor"], search_count=len(row["searches"]),
                logical_main=sum(k == "short" and n == 28 for _, k, n in screens),
                batches=screens, replacements=repl, search=row["searches"], planner=row["planner"],
                far_interventions=far, actions=actions, optical_body=snapshot, events=events,
                placements=placements, memory=row["memory"])
    if not treatment and c["index"] in (1, 9):
        archived = _read(teacher.ROOT / "teacher" / f"{c['index']:03d}.json.gz")["record"]
        # Match literal event order, including all events emitted in the last exchange.
        # Adjacent exchanges may use the same native step number on opposite sides of its boundary.
        for key, actual in (("actions", actions), ("events", events), ("searches", row["searches"])):
            reference = archived[key][:len(actual)]
            if digest_json(actual) != digest_json(reference):
                first = next((i for i, (u, v) in enumerate(zip(actual, reference))
                              if digest_json(u) != digest_json(v)),
                             min(len(actual), len(reference)))
                raise ValueError(f"Exact reissue {c['id']}/{key} first differs at element {first}. "
                                 f"Factual {actual[first:first+1]}, archival {reference[first:first+1]}")
        data["matches_independent_teacher_prefix"] = True
    return data


def run(core):
    p = seal()
    start = process_time()
    teacher.worker([core], "teacher")
    deadline = start + p["campaign_cpu_cap_s"]
    for c in p["cards"]:
        for treatment in (False, True):
            name = "veto" if treatment else "stock"
            f = ROOT / f"{c['id']}-{name}.json.gz"
            if f.exists():
                old = _read(f)
                if old["plan"] != _hash(PLAN) or old["id"] != c["id"]:
                    raise ValueError("Saved branch belongs to another protocol")
                deadline -= old["cpu_s"]
                continue
            if process_time() >= deadline:
                report()
                return
            d = role(c, p, treatment, deadline)
            _write(f, dict(d, plan=_hash(PLAN)))
            print(c["id"], name, d["legal"], d["answered"], d["censor"], d["search_count"],
                  len(d["replacements"]), round(d["cpu_s"], 2), flush=True)
    report()


def compare(old, new):
    acts = list(zip(old["actions"], new["actions"]))
    changed = [i for i, (a, b) in enumerate(acts) if a != b]
    material = [i for i, (a, b) in enumerate(acts)
                if max(abs(x-y) for x, y in zip(a, b, strict=True)) > .05]
    n0 = changed[0] if changed else len(acts)
    if any(a[k] != b[k] for a, b in zip(old["optical_body"][:n0], new["optical_body"][:n0],
                                       strict=True) for k in ("x", "q", "ref")):
        raise ValueError("Independent runs lacked exact prefix optical/command parity")
    a0, b0 = ([r for r in d["events"] if r["time"] <= n0 / 60 + 1e-8] for d in (old, new))
    if a0 != b0:
        raise ValueError("Changed physics before the first changed actual command")
    if changed:
        a, b = old["optical_body"][n0], new["optical_body"][n0]
        if any(a[k] != b[k] for k in ("x", "q", "ref")):
            raise ValueError("The first changed actual command did not use identical observations")
    lo, ln = [rally_outcomes(r["events"]) for r in (old, new)]
    o, n = [d["placements"]["delivered"] for d in (old, new)]
    common = []
    for i, (a, b) in enumerate(zip(o, n)):
        if arrival(old["events"], a) == arrival(new["events"], b):
            common.append(dict(index=i + 1, legal=[lo[i]["legal"], ln[i]["legal"]],
                               answered=[lo[i]["powered"], ln[i]["powered"]]))
    if o and n and (not common or common[0]["index"] != 1):
        raise ValueError("Opening receipt changed before any near strike")
    s0 = {s["tick"]: s for s in old["search"]}
    s1 = {s["tick"]: s for s in new["search"]}
    compared_searches = sorted(set(s0) & set(s1) & set(map(int, new["replacements"])))
    different = lambda i: {k: s0[i].get(k) for k in ("chosen", "prepare", "target_errors")} != {
        k: s1[i].get(k) for k in ("chosen", "prepare", "target_errors")}
    d = dict(id=old["id"], width=old["width"], shared_issued_prefix=n0,
             archive_prefix=old.get("matches_independent_teacher_prefix"),
             first_changed_tick=n0 if changed else None, controls_changed=len(changed),
             materially_different_controls=len(material), common_receipts=common,
             same_clock_vetoes_through_first_changed_command=sum(i <= n0 for i in compared_searches),
             different_same_clock_vetoes_through_first_changed_command=
                sum(i <= n0 and different(i) for i in compared_searches),
             distinct_choices_at_common_ticks=sum(different(i) for i in compared_searches),
             stock_warm_selected=sum((s.get("chosen") or "").startswith("warm") for s in old["search"]),
             veto_replacements=dict(Counter(new["replacements"].values())))
    for key in ("legal", "answered", "offers", "clocks", "search_count", "logical_main", "terminal",
                "censor", "cpu_s"):
        d[key] = [r[key] for r in (old, new)]
    d["logical_candidates"] = [r["planner"]["native_candidates"] for r in (old, new)]
    d["output_lease_clocks"] = [r["planner"].get("screened_ticks", 0) for r in (old, new)]
    d["phase_budgets"] = [dict(Counter(f"{k}:{n}" for _, k, n in r["batches"])) for r in (old, new)]
    d["actions_sha"] = [digest_json(r["actions"]) for r in (old, new)]
    return d


def report():
    p = seal()
    rows, missing = [], []
    for c in p["cards"]:
        files = [ROOT / f"{c['id']}-{k}.json.gz" for k in ("stock", "veto")]
        if not all(f.exists() for f in files):
            missing.append(c["id"])
            continue
        rows.append(compare(*map(_read, files)))
    data = dict(roles=["stock", "veto"], plan=_hash(PLAN), rows=rows, missing=missing)
    _write(ROOT / "results.json", data)
    return data


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("seal", "run", "report"))
    parser.add_argument("--core", type=int, default=0)
    args = parser.parse_args()
    if args.stage == "seal":
        seal()
    elif args.stage == "run":
        run(args.core)
    else:
        report()
