"""CL1972. Offline numeric demonstrations. No camera, device or control interface."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import BadZipFile, ZipFile

from . import field_receipts as reader
from .ready_kit_motor import MOTORS, Memory, Practice
from .ready_kit_replay import demonstration, replay, review

OFFERS = 12
NOTICE = "Offline only. Synthetic demonstrations and saved observations cannot authorize motion."


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


class Bundle:
    """Read only the branch chosen for the current offer. No extracted files."""

    def __init__(self, archive):
        self.archive = archive
        manifest = archive.read("manifest.json")
        self.identity = sha256(manifest).hexdigest()
        self.files = json.loads(manifest)
        motor = json.loads(self.read("motor.json"))
        if tuple(motor["order"]) != MOTORS:
            raise ValueError("Incompatible motor order")
        self.weights = motor["weights"]
        self.bank = Practice(self.read("practice.bin"), motor["scale"])

    def read(self, name):
        data = self.archive.read(name)
        if sha256(data).hexdigest() != self.files[name]:
            raise ValueError("Corrupt example package")
        return data


def snapshot(kit, through, memory):
    payload = dict(schema="cl1972-carry-1", package=kit.identity, through=through,
                   memory=asdict(memory))
    return dict(payload, checksum=sha256(canonical(payload)).hexdigest())


def restore(kit, data):
    """Validate the complete snapshot before accepting any fields."""
    try:
        i = data["through"]
        m = Memory(**data["memory"])
        if (type(i) is int and 1 <= i <= OFFERS and type(m.count) is int and 0 <= m.count <= i
                and isinstance(m.belief, list) and len(m.belief) == 3
                and all(type(x) is float and -.12 <= x <= 2.66 for x in m.belief)
                and (m.count or not any(m.belief)) and snapshot(kit, i, m) == data):
            return i, Memory(m.count, tuple(m.belief))
    except (TypeError, KeyError, ValueError, OverflowError):
        pass
    raise ValueError("Invalid demo checkpoint")


def history(kit, start, through, mode):
    first, memory = start
    rows = []
    for n in range(first+1, through+1):
        k = memory.choose() if mode in ("online", "restored") else MOTORS.index(mode)
        record = json.loads(kit.read(f"offers/{n:02}-{k}.json"))
        trace = replay(record, kit.weights[k])
        evidence = demonstration(trace)
        if mode in ("online", "restored"):
            memory = kit.bank.learn(memory, evidence)
        if mode == "restored":
            _, memory = restore(kit, json.loads(canonical(snapshot(kit, n, memory))))
        rows.append((k, memory, tuple(p.change for p in trace.proposals), bool(evidence)))
    return rows


def demo(kit, through=OFFERS, resume=None):
    start = (0, Memory()) if resume is None else restore(kit, resume)
    if not start[0] < through <= OFFERS:
        raise ValueError("Empty demonstration window")
    carry = history(kit, start, through, "online")
    if carry != history(kit, start, through, "restored"):
        raise ValueError("Checkpoint restart changed replay")
    frozen = history(kit, (start[0], Memory()), through, "broad")
    quick = history(kit, (start[0], Memory()), through, "quick")
    # All inference and restart checks have finished. Grade only now.
    grades = json.loads(kit.read("grades.json"))
    offers = []
    for i, (online, base, fast) in enumerate(zip(carry, frozen, quick), start[0]+1):
        k, m, actions, updated = online
        first = next((j for j, (x, y) in enumerate(zip(actions, base[2]), 1) if x != y), None)
        offer = dict(offer=i, motor=MOTORS[k], updated=updated,
                     first_changed_read=first, cumulative_updates=m.count)
        for role, run in (("online", online), ("broad", base), ("quick", fast)):
            offer[role] = grades[i-1][run[0]]
        offers.append(offer)
    return dict(offers=offers, restart_identical=True, start_after=start[0],
                checkpoint=snapshot(kit, through, carry[-1][1]))


def totals(offers, role):
    rows = [o[role] for o in offers]
    powers = [r["power"] for r in rows]
    return dict(offers=len(rows), cues=sum(r["active"] for r in rows), returns=sum(powers),
                at_least={str(k): sum(p >= k for p in powers) for k in (1, 2, 3, 4, 8)},
                online_openings_gained=sum(bool(o["online"]["power"]) and not o[role]["power"]
                                           for o in offers),
                online_openings_displaced=sum(bool(o[role]["power"]) and not o["online"]["power"]
                                              for o in offers),
                **{k: round(sum(r[k] for r in rows)/len(rows), 3) for k in
                   ("measured_turns_s", "measured_jerk_speed", "after_expiry_counts")})


def print_demo(report):
    print(NOTICE)
    print("CL1963 simulation replay. Counts are powered returns after first contact.")
    print("Offer  Chosen  Updates  First changed read  Online  Broad frozen  Fixed quick")
    for o in report["offers"]:
        print(f'{o["offer"]:>5}  {o["motor"]:<6}  {o["cumulative_updates"]:>7}  '
              f'{o["first_changed_read"] or "-":>18}  {o["online"]["power"]:>6}  '
              f'{o["broad"]["power"]:>12}  {o["quick"]["power"]:>11}')
    print("Totals for this replay window")
    for role, t in report["totals"].items():
        print(f'{role:>6}   {t["returns"]} returns, {t["at_least"]["2"]} pairs, '
              f'{t["cues"]}/{t["offers"]} strict cues')
    print("Restart matched every rounded decision and memory state.")
    print("Only online choice learns. Changed reads compare against broad, starting at read 1.")
    print("A dash means no rounded change. Missed cues stay in the totals.")


def print_review(rows, examples):
    print(NOTICE)
    print("Synthetic v3 examples" if examples else "Saved Ready v3 review")
    print("Observer only. Broad and any saved choice stay frozen on the logged receipts.")
    for i, row in enumerate(rows, 1):
        if "error" in row:
            print(f'{i}  Rejected. {row["error"]}')
            continue
        cue = row["strict_cue_ms"]
        timing = "no matched cue" if cue is None else f'{cue:+.1f} ms from logged activation'
        issues = ", ".join(row["record_issues"]) or "complete"
        print(f'{i}  {row["exchanges"]} reads, {issues}, {timing}')
        print(f'   {row["different_issued"]}/{row["proposal_reads"]} shadow proposals differ, '
              f'{row["outside_practiced_step"]} logged pitch steps above practice, '
              f'{row["stop"] or "no shadow stop"}')
        if row["active_exchange_ms"]:
            p95 = row["active_exchange_ms"][1]
            pitch = row["first_pitch_motion_ms"]
            timing = "no resolved pitch movement" if pitch is None else f'pitch movement at +{pitch:g} ms'
            print(f'   First pitch step up to {row["opening_pitch_counts"]} counts, {timing}')
            print(f'   {p95:g} ms active exchange p95, '
                  f'{row["proposals_outside_local_bounds"]} proposals outside recorded bounds')
        print(f'   {row["stale_reads"]} stale reads, {row["empty_reads"]} empty batches, '
              f'{row["moved_after_retained"]}/{row["retained_endpoints"]} '
              'retained intervals with measured movement')
        c = row["checkpoint_comparison"]
        if c:
            print(f'   Saved {c["motor"]} differs from broad on '
                  f'{c["changed_vs_broad"]}/{c["shared_reads"]} shared proposals, '
                  f'{c["outside_local_bounds"]} outside recorded bounds')
    print("Cue and movement counts cannot establish hand separation, contact or bounce quality.")


def main():
    parser = argparse.ArgumentParser(description=NOTICE)
    jobs = parser.add_subparsers(dest="job", required=True)
    demo_job = jobs.add_parser("demo", help="Replay the bundled 12-offer simulation.")
    demo_job.add_argument("--through", type=int, default=OFFERS, help="Last offer to include, 1-12.")
    demo_job.add_argument("--resume", type=Path, help="Earlier demo checkpoint.")
    demo_job.add_argument("--save", type=Path, help="Create a new demo checkpoint. Never overwrites.")
    review_job = jobs.add_parser("review", help="Read saved desk PAN v3 JSON files in argument order.")
    review_job.add_argument("file", type=Path, nargs="*", help="Local copies. No files runs the examples.")
    review_job.add_argument("--compare", type=Path, help="Compare a frozen demo checkpoint to broad.")
    for job in (demo_job, review_job):
        job.add_argument("--json", action="store_true", help="Print detailed aggregate data.")
    args = parser.parse_args(sys.argv[1:] or ["demo"])
    try:
        with ZipFile(sys.argv[0]) as archive:
            kit = Bundle(archive)
            if args.job == "demo":
                saved = None if args.resume is None else reader.load(args.resume)
                result = demo(kit, args.through, saved)
                result["totals"] = {k: totals(result["offers"], k) for k in ("online", "broad", "quick")}
                if args.save:
                    with args.save.open("xb") as f:
                        f.write(canonical(result["checkpoint"])+b"\n")
                if args.json:
                    print(json.dumps(dict(notice=NOTICE, synthetic=True, **result), indent=2))
                else:
                    print_demo(result)
            else:
                rows = []
                comparison = None
                if args.compare is not None:
                    _, memory = restore(kit, reader.load(args.compare))
                    slot = memory.choose()
                    comparison = MOTORS[slot], kit.weights[slot]
                for item in args.file or range(1, 4):
                    try:
                        raw = (reader.load(item) if args.file else
                               json.loads(kit.read(f"examples/{item}.json")))
                        rows.append(review(raw, kit.weights[2], comparison))
                    except reader.InvalidRecord as exc:
                        rows.append(dict(error=str(exc)))
                    except (ValueError, TypeError, ArithmeticError):
                        rows.append(dict(error="Unsupported observation record"))
                if args.json:
                    print(json.dumps(dict(notice=NOTICE, examples=not args.file, records=rows), indent=2))
                else:
                    print_review(rows, not args.file)
                return 2 if any("error" in row for row in rows) else 0
    except FileExistsError:
        parser.error("Checkpoint already exists. Choose a new output file.")
    except (OSError, KeyError, TypeError, ValueError, BadZipFile, ArithmeticError):
        parser.error("Check the kit, demo checkpoint, output path and replay range.")
    return 0
