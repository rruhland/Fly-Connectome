"""Read existing numeric Ready v3 drops in order. No device or file outputs."""
import argparse
from hashlib import sha256
import json
import sys
from zipfile import BadZipFile, ZipFile

from . import ready_transfer85 as policy
from .ready_edge_cli import _local

NOTICE = ("Offline comparison only. Movement follows logged targets. Proposed changes "
          "cannot verify contact, readiness or safety. Keep results private.")
MODULES = ("__init__", "edge_return_session", "field_receipts", "field_session", "field_vision",
           "ready_edge", "ready_edge_memory", "ready_edge_replay", "ready_edge_cli", "ready_kit_motor",
           "release_optics", "ready_transfer85", "ready_transfer85_cli", "ready_transfer85_queue")
FILES = {"__main__.py", "settings.json", "demo.json", *("edge/"+k+".py" for k in MODULES)}


def contents(program):
    with ZipFile(program) as z:
        if (set(z.namelist()) != FILES | {"manifest.json"} or len(z.namelist()) != len(FILES)+1
                or any(x.file_size > 4*1024**2 for x in z.infolist())):
            raise ValueError("Unexpected program contents")
        if json.loads(z.read("manifest.json")) != {k: sha256(z.read(k)).hexdigest() for k in FILES}:
            raise ValueError("Program contents changed")
        return json.loads(z.read("settings.json")), json.loads(z.read("demo.json"))


def demo(tapes, model):
    histories = {}
    for key, records in tapes["series"].items():
        memory = policy.Memory()
        reports = []
        for record in records:
            row = policy.replay(record, model, memory, reference=tapes["reference"])
            policy.verify_simulation(row, posture=key == "prepared", model=model)
            reports.append(row.report(model))
            memory = row.after
        histories[key] = reports
    return dict(source="Simulated MJPG recordings with latest wrist pairing",
                notice=NOTICE, histories=histories)


def review(names, model):
    session = policy.Session(model)
    offers = []
    for i, name in enumerate(names, 1):
        try:
            row = session.consume(_local(name))
            offers.append(row.report(model))
        except (ValueError, TypeError, AttributeError, IndexError, KeyError, RecursionError, ArithmeticError):
            raise ValueError(f"Record {i} failed validation. Use plain local .json filenames in order "
                             "from one strict Ready v3 session and unchanged held reference.") from None
    return dict(source="Synthetic Ready copies" if session.synthetic else "Local Ready copies",
                notice=NOTICE, offers=offers)


def display(offers):
    print("                              Starting offset       Updates so far")
    print("Drop   Active   Different    Held   Next proposal   Motor   Posture")
    shown = False
    for i, o in enumerate(offers, 1):
        next_posture = o["posture_next"]["carry"]
        reason = "  skipped ("+", ".join(o["reasons"])+")" if o["reasons"] else ""
        print(f"{i:4} {o['active']:8} {o['changed_vs_frozen']:11} {o['observed_offset']:7} "
              f"{next_posture:15} {o['next_updates']:7} {o['next_posture_updates']:9}{reason}")
    for i, o in enumerate(offers, 1):
        if not shown and (d := o["first_difference"]):
            print(f"First active difference on drop {i}, read {d['read']} at {d['elapsed_ms']} ms.")
            print("Shoulder lift, elbow flex and wrist flex in nominal counts")
            for k in ("carry", "frozen", "observed_issue", "measured_next"):
                print(f"  {k:18}", d[k] if d[k] is not None else "unavailable")
            shown = True
    errors = [o["prior_bias_error_mm_s"] for o in offers if o["prior_posture_updates"]
              and o["prior_bias_error_mm_s"] is not None]
    if errors:
        print(f"Prior deflection error on {len(errors)} later readings in apparent mm/s")
        for key in ("carry", "frozen", "first", "opposite"):
            print(f"  {key:18}", round(sum(z[key] for z in errors)/len(errors), 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("mode", choices=("demo", "review"))
    parser.add_argument("names", nargs="*")
    parser.add_argument("--json", action="store_true", help="Print relative numeric results")
    args = parser.parse_args()
    if (args.mode == "demo") == bool(args.names):
        parser.error("Use demo alone or review followed by local .json filenames in order.")
    try:
        model, tapes = contents(sys.argv[0])
        result = demo(tapes, model) if args.mode == "demo" else review(args.names, model)
    except (ValueError, OSError, BadZipFile) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, allow_nan=False, sort_keys=True, separators=(",", ":")))
        return
    print(result["source"])
    print(NOTICE)
    print("Active counts proposal reads. Different compares against frozen memory.")
    print("Offsets are hypothetical elbow and wrist changes in nominal simulation counts.")
    if "histories" in result:
        for key in ("neutral", "prepared"):
            print("\nFixed held target" if key == "neutral" else "\nSeparate simulated preparation")
            display(result["histories"][key])
    else:
        print("Zero is the first held reference. No preparation is assumed.")
        display(result["offers"])
