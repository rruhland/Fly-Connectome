"""Offline Ready v3 waiting, acknowledgments and carryover from numeric copies."""
import argparse
from hashlib import sha256
import json
from statistics import median
import sys
from zipfile import BadZipFile, ZipFile

from . import ready_clock92 as clock
from .ready_clock92 import policy
from .ready_edge_cli import _local

NOTICE = ("Offline proposals only. Only the logged target preceded each measured response. "
          "A change cannot establish contact, release, readiness or safety. Keep results private.")


def contents(program):
    with ZipFile(program) as z:
        names = z.namelist()
        if (len(set(names)) != len(names) or any(f.file_size > 4*1024**2 for f in z.infolist())
                or "manifest.json" not in names
                or {k:sha256(z.read(k)).hexdigest() for k in names if k!="manifest.json"}
                   != json.loads(z.read("manifest.json"))):
            raise ValueError("Unexpected package contents")
        return json.loads(z.read("settings.json")),json.loads(z.read("demo.json"))


def report(row,frozen,prior):
    audit = policy.audit
    proposals = row.proposals
    steps = row.attempt.steps
    diff = audit._diff(proposals,frozen.proposals)
    first = audit._contrast(row,proposals,frozen.proposals,diff[0]) if diff else None
    if first and not first["logged_active"]:
        first["measured_next"] = None
    active = [s for s in steps if s.receipt and s.observation.active]
    waiting = [s.observation for s in steps if s.receipt and not s.observation.active]
    paired = [i for i,p in enumerate(proposals) if p.enabled and steps[i].observation.active
              and steps[i].receipt.valid]
    different = sum(audit._pitch(proposals[i]) !=
                    policy.base.counts(steps[i].receipt.issued,steps[i].observation.ref)[1:4]
                    for i in paired)
    intervals = [round(1000*(b.observation.time-a.observation.time),3)
                 for a,b in zip(active,active[1:])]
    latency = [round(1000*(s.receipt.ack-s.observation.time),3) for s in active]
    retained = [(a,b) for a,r,b in row.attempt.transitions() if r.retained]
    return dict(steps=len(proposals),waiting=len(waiting),waiting_frames=sum(len(o.frames) for o in waiting),
        waiting_blank=sum(not o.frames for o in waiting),waiting_multi=sum(len(o.frames)>1 for o in waiting),
        idle_gaps=row.gaps,logged=len(active),overlap=len(paired),
        proposed=sum(p.enabled for p in proposals),changed_vs_observed=different,
        median_interval_ms=median(intervals) if intervals else None,max_interval_ms=max(intervals,default=None),
        median_sample_to_ack_ms=median(latency) if latency else None,
        retained_measured=len(retained),moved_after_retained=sum(any(policy.base.counts(b.q,a.q))
                                                                 for a,b in retained),
        changed_vs_frozen=len(diff),first_difference=first,updates=row.memory.count,
        preceding_proposals=sum(p.enabled for p in prior.proposals["carry"]),
        preceding_updates=prior.after.curve.count,reasons=row.reasons)


def history(records,model,*,local=False):
    """A fresh series. Local inputs must share one chronological held reference."""
    session = policy.Session(model)
    curve = clock.Curve()
    offers = []
    for i,value in enumerate(records,1):
        try:
            if local:
                record = _local(value)
                prior = session.consume(record)
            else:
                # Simulated rooms use one local time origin per release. Only the
                # sealed public demo uses this convention. Never infer file order.
                record = value
                prior = policy.replay(record,model,session.memory)
                session.memory = prior.after
            row = clock.replay(record,model,curve)
            frozen = clock.replay(record,model,clock.Curve())
            offers.append(report(row,frozen,prior))
            curve = row.memory
        except (ValueError, OSError, TypeError, AttributeError, IndexError, KeyError,
                RecursionError, ArithmeticError):
            raise ValueError(f"Record {i} failed validation. Use plain local .json names in chronological "
                             "order from one strict Ready v3 session at a stable held reference.") from None
    return dict(offers=offers,synthetic=not local or session.synthetic)


def show(offers):
    print("Drop  Wait reads  Wait frames  Gaps  Logged  Proposed  Overlap  Changed  Updates  CL2085 updates")
    for i,o in enumerate(offers,1):
        skip = "   skipped ("+", ".join(o["reasons"])+")" if o["reasons"] else ""
        print(f"{i:4} {o['waiting']:11} {o['waiting_frames']:12} {o['idle_gaps']:5} {o['logged']:7} "
              f"{o['proposed']:9} {o['overlap']:8} {o['changed_vs_frozen']:8} {o['updates']:8} "
              f"{o['preceding_updates']:15}{skip}")
    for i,o in enumerate(offers,1):
        if d := o["first_difference"]:
            print(f"First difference on drop {i}, read {d['read']}, {d['elapsed_ms']} ms from first sample.")
            print("Shoulder lift, elbow flex and wrist flex changes in nominal simulation counts")
            for key in ("carry","frozen","observed_issue","measured_next"):
                print(f"  {key:18}", d[key] if d[key] is not None else "unavailable")
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("mode",choices=("demo","review"))
    parser.add_argument("names",nargs="*")
    parser.add_argument("--json",action="store_true",help="Show only relative, numeric comparisons")
    args = parser.parse_args()
    if (args.mode=="demo")==bool(args.names):
        parser.error("Use demo alone or review followed by local .json filenames in order")
    try:
        model,series = contents(sys.argv[0])
        if args.mode=="demo":
            histories = {key:history(records,model) for key,records in series.items()}
        else:
            histories = {"local":history(args.names,model,local=True)}
    except (ValueError,BadZipFile,OSError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(dict(notice=NOTICE,histories=histories),allow_nan=False,
                         sort_keys=True,separators=(",",":")))
        return
    print(NOTICE)
    print("Wait excludes the activation read. Changed compares with a fresh learner on the same inputs.")
    for k,h in histories.items():
        print("\n"+k+(" (synthetic)" if h["synthetic"] else " (private)"))
        show(h["offers"])
