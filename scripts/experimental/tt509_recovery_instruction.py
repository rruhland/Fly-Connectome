"""Teach the same direct arm using paid recoveries after real motor deviations."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from inspect import getsource
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from . import tt507_paid_phase_course as clean
from .tt4_transfer_trial import _hash, _read, _write
from .tt462_streak_witness import native_stats, verify_draws
from .tt_rally_credit import rally_outcomes

ROOT = Path("artifacts/tt509_recovery_instruction")
PLAN = ROOT / "protocol.json"
CHECKPOINTS = {r: ROOT/f"{r}.npz" for r in ("clean", "perturbed")}
ROLES = ("entrance", "clean", "perturbed")
PROBE, FRESH, REST = 3, 8, 4
MAX_PULSES, PULSE_CLOCKS = 2, 2
LEVEL, PEAK, MIN_ERROR = .25, .16, .25
MIN_ENCODER_SHIFT, TRAIN_BUDGET = .003, 180.


def seal():
    if PLAN.exists():
        p = _read(PLAN)
        if any(_hash(Path(k)) != v for k, v in p["pins"].items()):
            raise ValueError("Registered source, assignment, or policy changed")
        return p
    c = clean.seal()
    retained = [x for w in ("compact", "lateral")
                for x in [k for k in c["protected"] if k["scope"] == w][:REST//2]]
    pins = [Path(__file__), clean.PLAN, Path(clean.__file__), clean.phase.PLAN,
            clean.phase.WEIGHTS, clean.STOCK.PLAN, clean.STOCK.ROOT/"residual.npz",
            clean.block_tape(1), clean.checkpoint(1), *[Path(r["file"]) for r in retained]]
    p = dict(schema="TT509_student_directed_recovery_instruction_v1",
             cards=c["cohorts"][0], shots=c["shots"], fresh=c["assessment"][:FRESH], retained=retained,
             clean_source=str(clean.block_tape(1)), entrance=clean.digest(0),
             knobs=dict(stage_one_plays=PROBE, max_pulses_per_point=MAX_PULSES,
                        ticks_per_pulse=PULSE_CLOCKS, fraction_of_concurrent_error=LEVEL,
                        max_increment_difference=PEAK, minimum_concurrent_error=MIN_ERROR,
                        minimum_measured_probe_shift_rad=MIN_ENCODER_SHIFT,
                        acquisition_cpu_s=TRAIN_BUDGET, powered_answer_cap=clean.CAP),
             method="Same TT507 first instructional assignment, entrance and mentor duty. At a new "
                    "owned early lease issue two small signed steps toward TT503's simultaneous proposed "
                    "action when proposals differ materially. Continue the original teacher on the body "
                    "it now truly observes. Teach only actual post-replan controls within a paid receipt. "
                    "Mark an unaltered clean tape with the same public trigger. Append equal numbers "
                    "of chronological paid keys by release and age to each unchanged entrance.",
             stop="First three assigned starts must physically displace two exact paired bodies by "
                  "at least .003 rad L2 at the following five-clock replan and earn at least one actual "
                  "powered recovery receipt. Otherwise stop without using the remainder or held. "
                  "After six assignments require paired labels from >=2 independent releases and "
                  ">=15 equally budgeted controls. No adaptive pulse, dose or threshold sweep.",
             exam="Same frozen TT503 direct architecture, no mentor, simulator look-ahead, perturbation "
                  "or updates. First native natural point only on first eight independently assigned "
                  "TT507 exam launches under both new fits and frozen entrance. Four previously paid "
                  "TT503 natural starting points are retention, two per width. Reuse archived entrance "
                  "points when already available.",
             pins={str(z):_hash(z) for z in pins})
    ROOT.mkdir(exist_ok=True)
    _write(PLAN, p)
    return _read(PLAN)


class Pulses:
    def __init__(self):
        self.schedules, self.rows = {}, {}

    def issue(self, k, ordinal, age, claim, x, intent, guess, searches):
        u, g = np.asarray(intent), np.asarray(guess)
        err = g-u
        peak = float(np.max(abs(err)))
        early = x is not None and -.80 < x[1] < -.49 and x[4] < -.9
        if (claim and early and searches and age == 0 and peak >= MIN_ERROR
                and len(self.schedules) < MAX_PULSES and ordinal not in self.schedules):
            self.schedules[ordinal] = k
        start = self.schedules.get(ordinal)
        if not (claim and start is not None and 0 <= k-start < PULSE_CLOCKS):
            return u
        scale = min(LEVEL, PEAK/max(peak,1e-12))
        action = u + scale*err
        if np.any(abs(action) > .8+1e-12) or not np.all(np.isfinite(action)):
            raise ValueError("Disturbance escaped the actual actuator interval")
        self.rows[k] = dict(clock=k, ordinal=ordinal, pulse_start=start, teacher_intent=u.tolist(),
                            simultaneous_student_proposal=g.tolist(), physical=action.tolist(),
                            signed_error=err.tolist(), scale=scale,
                            material=bool(np.max(abs(action-u)) > .025))
        return action


def edited_practice(io):
    """Apply two checked edits to TT507 in an independent module dictionary."""
    raw = getsource(clean.practice_point)
    old = "            issued=limited(goal,ref,stride,lo,hi);guess=limited(target,ref,stride,lo,hi);"
    new = old + ("\n            issued=tt509_io.issue(k,ord,age,claim,x,issued,guess,"
                 "len(teacher.notes)-search_calls)")
    end = "    audit(out);return util.normalize(out)"
    out = ("    r['student_directed_pulses']=list(tt509_io.rows.values())\n"
           "    r['student_directed_schedule']=tt509_io.schedules\n"
           "    tt509_audit(out);return util.normalize(out)")
    if raw.count(old) != 1 or raw.count(end) != 1:
        raise ValueError("Unreviewed TT507 stock teaching function")
    env = dict(vars(clean), tt509_io=io, tt509_audit=checked_receipts)
    exec(compile(raw.replace(old,new).replace(end,out),str(Path(__file__))+":lesson","exec"),env)
    return env["practice_point"]


def checked_receipts(row):
    r = row["record"]
    pulses = {d["clock"]:d for d in r.get("student_directed_pulses",[])}
    stride, lo, hi = map(np.asarray,r["calibration"])
    clean_rows = []
    for z in r["public"]:
        p = pulses.get(z["t"])
        if p is None:
            clean_rows.append(z)
            continue
        intended = clean.limited(np.asarray(z["target"]),np.asarray(z["ref"]),stride,lo,hi)
        if (not z["actual_owned"] or z["ordinal"]!=p["ordinal"]
                or not np.array_equal(intended,p["teacher_intent"])
                or z["student_u"]!=p["simultaneous_student_proposal"] or z["u"]!=p["physical"]
                or not np.array_equal(p["physical"],intended+p["scale"]*np.asarray(p["signed_error"]))):
            raise ValueError("Teacher intent and physically executed pulse were conflated")
        # Exclude only these physical disturbance controls from the original credit audit.
        clean_rows.append(dict(z,actual_owned=False))
    receipts,out = clean.audit(dict(row,record=dict(r,public=clean_rows)))
    if len(pulses)>MAX_PULSES*PULSE_CLOCKS:
        raise ValueError("Disturbance exceeded the fixed practice allowance")
    return receipts,out


def schedules(r,polluted):
    tape = r["record"]
    if polluted:
        return {int(k):int(t) for k,t in tape["student_directed_schedule"].items()},tape["student_directed_pulses"]
    io = Pulses()
    for z in tape["public"]:
        if z["actual_owned"]:
            io.issue(z["t"],z["ordinal"],z["age"],True,z["opponent_x"],z["u"],z["student_u"],z["teacher_search"])
    return io.schedules,list(io.rows.values())


def measured_lessons(row,polluted):
    r = row["record"]
    assignments,touched = schedules(row,polluted)
    pulses = {z["clock"] for z in touched}
    g,out = checked_receipts(row)
    samples,trials = [],[]
    for i,t in sorted(assignments.items()):
        duty = next((v for v in g if v["ordinal"]==i),None)
        used = sorted(k for k in pulses if t<=k<t+PULSE_CLOCKS)
        after = [r["public"][k] for k in (duty["claim"] if duty else []) if k>used[-1]]
        beginning = next((s["t"] for s in after if s["teacher_search"]>0),None)
        eligible = [s["t"] for s in after if beginning is not None and s["t"]>=beginning
                    and s["opponent_x"] is not None and s["opponent_x"][4]<-.9]
        paid = bool(duty and duty["legal"] and beginning is not None)
        state = ("no_playable_ball" if duty is None else "paid" if paid else
                 "unresolved" if duty["reward"] is None else "fault" if not duty["legal"] else
                 "paid_without_replan")
        if paid:
            samples.extend(eligible)
        trials.append(dict(ordinal=i,onset=t,pulse_clocks=used,first_executed_replan=beginning,
                           target_rows=eligible if paid else [],legal=bool(duty and duty["legal"]),
                           powered=bool(duty and duty["powered"]),state=state,
                           width=row["card"]["exposure"]))
    return dict(id=row["id"],actual_legal=row["actually_legal"],total_offers=len(g),cpu=row["cpu"],
                trials=trials,candidate_positive_clocks=samples,unassigned_owned=out,
                terminal=next((e for e in reversed(r["events"]) if e["kind"] in ("point","let","timeout")),None),
                capped=bool(r["cap_answered"]))


def first_shift(control,treatment):
    a,b = (r["record"] for r in (control,treatment))
    pulses = b["student_directed_pulses"]
    if not pulses:
        return dict(id=treatment["id"],attempted=False)
    t = pulses[0]["pulse_start"]
    matched = (len(a["public"])>t and a["actions"][:t]==b["actions"][:t] and all(
        a["public"][t][k]==b["public"][t][k] for k in ("q","opponent_x","ref")))
    j = t+5
    if not matched or min(len(a["public"]),len(b["public"]))<=j:
        return dict(id=treatment["id"],attempted=True,exact_common_start=matched,encoder_shift_rad=None)
    qa,qb = (np.asarray(z["public"][j]["q"]) for z in (a,b))
    de = np.asarray(pulses[0]["signed_error"])
    act = np.asarray(pulses[0]["physical"])-np.asarray(pulses[0]["teacher_intent"])
    return dict(id=treatment["id"],attempted=True,onset=t,exact_common_start=True,
                encoder_shift_rad=float(np.linalg.norm(qa-qb)),error_l2=float(np.linalg.norm(de)),
                first_pulse_l2=float(np.linalg.norm(act)),
                error_alignment=float((act@de)/max(1e-12,np.linalg.norm(act)*np.linalg.norm(de))))


def measured_pairs(n):
    p = seal()
    control = _read(Path(p["clean_source"]))
    if control["plan"]!=_hash(clean.PLAN) or control["parent"]!=clean.digest(0):
        raise ValueError("Wrong clean course or entrance")
    rows,identities = [],{r["id"]:r for r in control["rows"]}
    for i,c in enumerate(p["cards"][:n]):
        path = ROOT/f"practice-{i}.json.gz"
        if not path.exists() or c["id"] not in identities:
            return None
        a,b = identities[c["id"]],_read(path)
        if (a["card"]!=b["card"] or a["shot"]!=b["shot"] or a["card"]!=c or
                a["record"]["parent"]!=p["entrance"] or b["record"]["parent"]!=p["entrance"]):
            raise ValueError("Physical perturbation is not paired to the actual clean course")
        rows.append((a,b))
    return rows


def commissioning():
    rows = measured_pairs(PROBE)
    if rows is None:
        return None
    shifts = [first_shift(a,b) for a,b in rows]
    paid = [measured_lessons(r,True) for _,r in rows]
    physical = sum((x.get("encoder_shift_rad") or 0)>=MIN_ENCODER_SHIFT for x in shifts)
    recovered = sum(t["powered"] and t["state"]=="paid" and bool(t["target_rows"])
                    for p in paid for t in p["trials"])
    result = dict(plan=_hash(PLAN),body_shifts=shifts,paid=paid,physically_different_releases=physical,
                  powered_recovery_receipts=recovered,**{"continue":physical>=2 and recovered>=1})
    _write(ROOT/"commissioning.json",result)
    return result


def fit():
    p = seal()
    rows = measured_pairs(len(p["cards"]))
    if rows is None:
        return None
    origin = clean.arrays(0)
    added = [([],[],[]) for _ in ROLES[1:]]
    ledger = []
    for a,b in rows:
        lessons = [measured_lessons(r,bool(i)) for i,r in enumerate((a,b))]
        groups = []
        for r,g in zip((a,b),lessons,strict=True):
            ages = defaultdict(list)
            for t in g["candidate_positive_clocks"]:
                u = r["record"]["public"][t]
                ages[u["age"]].append(u)
            groups.append(ages)
        used = Counter()
        for j in range(5):
            n = min(len(g[j]) for g in groups)
            used[j] += n
            for sink,g in zip(added,groups,strict=True):
                for u in g[j][:n]:
                    sink[0].append(u["key"])
                    sink[1].append(np.asarray(u["target"][:5])-np.asarray(u["cheap"][:5]))
                    sink[2].append(j)
        ledger.append(dict(id=a["id"],width=a["card"]["exposure"],clean=lessons[0],perturbed=lessons[1],
                           actual_first_body_shift=first_shift(a,b),matched_new=dict(used)))
    matched = len(added[0][2])
    releases = sum(bool(sum(z["matched_new"].values())) for z in ledger)
    approved = matched>=15 and releases>=2
    hashes = {}
    if approved:
        for role,data in zip(ROLES[1:],added,strict=True):
            X,Y,T = np.vstack((origin[0],data[0])),np.vstack((origin[1],data[1])),np.r_[origin[2],data[2]]
            dest = CHECKPOINTS[role]
            if not dest.exists():
                temp = ROOT/f"{role}.tmp.npz"
                np.savez_compressed(temp,keys=X,targets=Y,ages=T)
                temp.replace(dest)
            else:
                with np.load(dest) as f:
                    if any(not np.array_equal(f[k],v) for k,v in (("keys",X),("targets",Y),("ages",T))):
                        raise ValueError("Matched fit changed on resume")
            hashes[role] = _hash(dest)
    doc = dict(plan=_hash(PLAN),clean_tape_sha256=_hash(Path(p["clean_source"])),exposure=ledger,
               matched_labels_per_role=matched,matched_releases=releases,assessment_qualified=approved,
               checkpoint_sha256=hashes)
    _write(ROOT/"fit.json",doc)
    print("TT509 matched",matched,"from",releases,"releases,",approved,flush=True)
    return doc


def practice():
    p = seal()
    clean.worker([0],True)
    begun = process_time()
    existing = 0.
    for i,card in enumerate(p["cards"]):
        path = ROOT/f"practice-{i}.json.gz"
        if path.exists():
            doc = _read(path)
            if doc["plan"]!=_hash(PLAN) or doc["id"]!=card["id"]:
                raise ValueError("Another physical teacher branch is already stored")
            existing += doc["cpu"]
        else:
            if existing+process_time()-begun>=TRAIN_BUDGET:
                break
            doc = edited_practice(Pulses())((card,p["shots"][str(card["id"])],0))
            _write(path,dict(doc,plan=_hash(PLAN)))
            g = measured_lessons(doc,True)
            print("TT509 actual",i,card["id"],g["actual_legal"],len(g["trials"]),
                  len(g["candidate_positive_clocks"]),round(doc["cpu"],2),flush=True)
        if i==PROBE-1:
            z = commissioning()
            if z is None or not z["continue"]:
                return
    fit()


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("seal","practice","commissioning","fit"))
    globals()[cli.parse_args().stage]()
