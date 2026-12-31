"""Rehearse two synthetic histories or inspect saved numeric desk PAN Ready v3 copies offline."""
import argparse
from dataclasses import asdict
from math import isfinite
from statistics import median
import json
import sys
from zipfile import BadZipFile

from . import rehearsal114 as policy
from .ready_clock92_cli import contents, _local
from .rehearsal114 import reader, counts, TICK

NOTICE = ("Offline only. A fast reversal in closed fingers also triggered this learner. "
          "No clearance or safety decision. Encoders follow logged actions only. "
          "Keep private inputs and results local.")
AXES = reader.JOINTS[:5]


def ms(t):
    return round(1000*t, 4)


def movement(proposal):
    if proposal.enabled:
        return [round(x/TICK) for x in proposal.change]


def median_ms(items):
    if items:
        return ms(median(items))


def report(arms, *, detail=False):
    """Only the saved trajectory has a response. Compare alternatives on that prefix."""
    main = arms["carry"]
    steps = main.attempt.steps
    logged = [s for s in steps if s.receipt and s.observation.active]
    activation = logged[0].observation.time if logged else None
    blind = retained = moved = changed = overlap = earlier = 0
    decisions, slack, latencies, starts = [], [], [], []
    controls = {k: 0 for k in arms if k != "carry"}
    first = example = None
    outside = 0
    waiting = [s.observation for s in steps if s.receipt and not s.observation.active]
    for i, p in enumerate(main.proposals):
        step = steps[i]
        o, r = step.observation, step.receipt
        issued = list(counts(r.issued, o.ref))
        moves = {k: movement(a.proposals[i]) for k, a in arms.items()}
        own = moves["carry"]
        usable = o.valid and r.valid and not (r.hold or r.resumed)
        if o.active:
            starts.append(o.time)
            slack.append(.050-(r.ack-o.start))
            latencies.append(r.ack-o.time)
        if own is not None:
            if first is None:
                first = o.time
            if not o.active:
                blind += 1
            elif usable:
                overlap += 1
                changed += issued != own
            outside += any(not lo <= x+v <= hi for (lo, hi), x, v in
                           zip(o.limits, o.ref, p.change, strict=True))
        elif first is None and o.active and any(issued):
            earlier += 1
        following = steps[i+1].observation if i+1 < len(steps) else None
        measured = None
        if usable and following is not None and following.valid:
            measured = list(counts(following.q, o.q))
            if r.retained:
                retained += 1
                moved += any(measured)
        for k in controls:
            controls[k] += moves[k] != own
        row = dict(read=i+1, ms=ms(o.time), frames=len(o.frames), logged_active=o.active,
                   status=p.reason, proposed=moves, issued=issued, usable=usable,
                   next_encoder_delta=measured, ack_ms=ms(r.ack-o.time),
                   interval_ms=ms(o.time-steps[i-1].observation.time) if i else None,
                   retained=r.retained, wrote=r.wrote,
                   cue_age_ms=ms(o.time-p.cue.stamp) if p.cue else None,
                   remaining_ms=ms(slack[-1]) if o.active else None)
        if detail:
            decisions.append(row)
        if example is None and own != moves["fixed"]:
            example = row

    trigger = main.actor.trigger
    result = dict(reads=len(main.proposals), waits=len(waiting),
                  wait_frames=sum(len(o.frames) for o in waiting),
                  wait_empty=sum(not o.frames for o in waiting),
                  wait_multiple=sum(len(o.frames) > 1 for o in waiting),
                  logged=len(logged), proposed=sum(p.enabled for p in main.proposals),
                  overlap=overlap, proposed_in_wait=blind,
                  different_issue=changed, changes_before_proposal=earlier,
                  outside_recorded_limits=outside,
                  activation_ms=ms(activation) if activation is not None else None,
                  first_ms=ms(first) if first is not None else None,
                  delay_ms=ms(first-activation) if first is not None and activation is not None else None,
                  trigger_age_ms=ms(trigger[0]-trigger[1]) if trigger else None,
                  median_sample_ack_ms=median_ms(latencies),
                  median_interval_ms=median_ms([b-a for a, b in zip(starts, starts[1:])]),
                  minimum_remaining_ms=ms(min(slack)) if slack else None,
                  retained_intervals=retained, moved_after_retained=moved,
                  changed_vs=controls, first_difference=example,
                  curve_reads=main.after.curve.count, face_reads=main.after.face[-1],
                  supported_turn=bool(main.arcs), response=main.lag, rejected=main.reasons,
                  before=asdict(main.before), after=asdict(main.after))
    if detail:
        result["decisions"] = decisions
    return result


def history(records, model, *, local=False, detail=False):
    """Bundled simulations have independent local time origins. Local copies must be consecutive."""
    memories = {k: policy.Memory() for k in policy.ROLES}
    offers = []
    last = reference = synthetic = None
    for n, item in enumerate(records, 1):
        try:
            d = _local(item) if local else item
            flag = d.get("synthetic", False)
            if type(flag) is not bool or synthetic is not None and flag != synthetic:
                raise ValueError("Mixed recording types")
            synthetic = flag
            if local:
                initial = d["exchanges"][0]
                start = d.get("start", initial["start"] if flag else None)
                if (type(start) not in (int, float) or not isfinite(start) or start > initial["start"]
                        or last is not None and start <= last
                        or reference is not None and reference != initial["ref"]
                        or "start" in d and any(f["stamp"] <= start for f in d["samples"])):
                    raise ValueError("Discontinuous attempt")
                reference = initial["ref"]
                last = max(d["exchanges"][-1]["ack"],
                           (d.get("terminal_feedback") or {}).get("sampled", -float("inf")),
                           d["samples"][-1]["sampled"] if d["samples"] else -float("inf"))
            reviews = {k: policy.replay(d, model, memory, k) for k, memory in memories.items()}
            summary = report(reviews, detail=detail)
            summary["idle_gaps"] = sum(bool(r.get("idle_gap")) for r in d["exchanges"])
            offers.append(summary)
            memories = {k: v.after for k, v in reviews.items()}
        except (ValueError, OSError, TypeError, AttributeError, IndexError, KeyError,
                RecursionError, ArithmeticError):
            raise ValueError(f"Record {n} failed validation. Supply plain local .json names in order "
                             "from one strict Ready v3 desk PAN session at a stable reference.") from None
    return dict(synthetic=synthetic, offers=offers)


def supported(log, model):
    """Bundled negative example only. Stop on the cue without even a simulated active receipt."""
    actor = policy.Actor(model, policy.Memory(), "fixed")
    for i, row in enumerate(log, 1):
        frames = tuple(reader.Frame(**f) for f in row["frames"])
        o = reader.Observation(row["t"], None, tuple(row["q"]), tuple(row["ref"]),
                               None, None, row["blade"], frames, False, False, True)
        p = actor.predict(o)
        if p.enabled:
            return dict(read=i, elapsed_ms=ms(o.time), proposal=movement(p))
        actor.accept(reader.Receipt(o.ref, o.time, False, False, False, False, True))
    return None


def show(name, result, drop):
    print("\n"+name+(" (synthetic)" if result["synthetic"] else " (private)"))
    print("Drop  Wait  Logged  Proposed  Later ms  Overlap  Mismatch  Changed  Face  Curve")
    for i, row in enumerate(result["offers"], 1):
        delay = "-" if row["delay_ms"] is None else f'{row["delay_ms"]:.1f}'
        print(f'{i:4} {row["waits"]:5} {row["logged"]:7} {row["proposed"]:9} {delay:>9} '
              f'{row["overlap"]:8} {row["different_issue"]:9} {row["changed_vs"]["fixed"]:8} '
              f'{row["face_reads"]:5} {row["curve_reads"]:6}')
        if row["rejected"]:
            print("     No new memory. "+", ".join(row["rejected"]))
    if drop:
        row = result["offers"][drop-1]
        print(f'\nDrop {drop}. Times from first read in ms. Ack is from sampling. '
              'Gap is remaining logged exchange time.')
        print("Read      ms  Frames     Carry           Fixed          Logged         Next q         Ack      Gap")
        def fmt(x):
            return " ".join(f"{n:3d}" for n in x) if x is not None else "      -    "
        for d in row["decisions"]:
            def pitch(v):
                return fmt(v[1:4] if v is not None else None)
            gap = "-" if d["remaining_ms"] is None else f'{d["remaining_ms"]:.2f}'
            print(f'{d["read"]:4} {d["ms"]:7.1f} {d["frames"]:7} '
                  f'{pitch(d["proposed"]["carry"])}    {pitch(d["proposed"]["fixed"])}    '
                  f'{pitch(d["issued"])}    {pitch(d["next_encoder_delta"])}   {d["ack_ms"]:6.2f} {gap:>8}')
        print("Triples are shoulder lift, elbow flex and wrist flex changes in nominal counts.")
        print("A dash means unavailable or no proposal. The gripper is excluded.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("mode", choices=("demo", "review"))
    parser.add_argument("names", nargs="*")
    parser.add_argument("--drop", type=int, help="Show each read of this drop, counting from one")
    parser.add_argument("--json", action="store_true", help="Machine-readable report including all five axes")
    args = parser.parse_args()
    if (args.mode == "demo") == bool(args.names) or args.json and args.drop is not None:
        parser.error("Use demo alone or review with names. Choose --json or --drop.")
    try:
        model, demos = contents(sys.argv[0])
        payload = dict(notice=NOTICE, axes=AXES, counts_per_revolution=4096)
        detail = args.drop is not None or args.json
        if args.mode == "demo":
            payload["closed_fingers"] = supported(demos["negative"], model)
            series = {k: history(v, model, detail=detail) for k, v in demos["histories"].items()}
        else:
            series = {"local": history(args.names, model, local=True, detail=detail)}
        payload["histories"] = series
        if args.drop is not None and not all(1 <= args.drop <= len(h["offers"]) for h in series.values()):
            parser.error("Drop number out of range")
    except (ValueError, OSError, BadZipFile) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(payload, allow_nan=False, sort_keys=True, separators=(",", ":")))
        return
    print(NOTICE)
    if bad := payload.get("closed_fingers"):
        print(f'Simulated closed fingers triggered at {bad["elapsed_ms"]:.1f} ms. No active receipt or lesson.')
    print("Later is relative to logged activation. Mismatch compares usable logged issues on overlapping reads.")
    print("Changed compares against frozen memory. Face and Curve count cumulative updates.")
    for name, result in series.items():
        show(name, result, args.drop)
