"""Review only existing numeric Ready copies. No device interface or file outputs."""
import argparse
from hashlib import sha256
import json
from itertools import chain
from pathlib import Path
import re
import sys
from zipfile import BadZipFile, ZipFile

from . import ready_flex67 as fit

FILES = {"__main__.py", "review/__init__.py", "review/field_receipts.py",
         "review/ready_flex67.py", "review/ready_flex67_cli.py", "demo.json", "models.json"}
NOTICE = ("Offline diagnostic only. These simulated responses cannot certify a stopped arm, "
          "contact or readiness. Keep local results private.")


def contents(file):
    with ZipFile(file) as z:
        if (set(z.namelist()) != FILES | {"manifest.json"} or len(z.namelist()) != len(FILES)+1
                or any(x.file_size > 4*1024**2 for x in z.infolist())):
            raise ValueError("Unexpected archive contents")
        expected = json.loads(z.read("manifest.json"))
        if expected != {key:sha256(z.read(key)).hexdigest() for key in FILES}:
            raise ValueError("Archive contents changed")
        return json.loads(z.read("demo.json")), json.loads(z.read("models.json"))


def records(names):
    """Require chronological copies of one session. Suppress content and paths on errors."""
    last = synthetic = None
    for i, name in enumerate(names, 1):
        try:
            if (not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,239}\.[Jj][Ss][Oo][Nn]", name)
                    or re.fullmatch("CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9]", name.split(".")[0].upper())):
                raise ValueError("Invalid name")
            record = fit.reader.load(Path(name))
            flag = record.get("synthetic", False)
            if type(flag) is not bool or synthetic is not None and synthetic != flag:
                raise ValueError("Mixed recording types")
            synthetic = flag
            # Validate before chronology, and never emit partial results.
            fit.reader.parse(record)
            if last is not None and record["exchanges"][0]["start"] <= last:
                raise ValueError("Overlapping recordings")
            last = max(record["exchanges"][-1]["ack"],
                       (record.get("terminal_feedback") or {}).get("sampled", -float("inf")),
                       record["samples"][-1]["sampled"] if record["samples"] else -float("inf"))
        except (ValueError, TypeError, AttributeError, IndexError, KeyError, RecursionError, ArithmeticError):
            raise ValueError(f"Record {i} failed validation. Use local .json names in order "
                             "from one strict Ready v3 session.") from None
        yield record


def overlap(support, models, tolerance):
    """For display only. Do not compare the two unrelated scale factors."""
    if not support["responses"]:
        return None
    return [number for number, response, delay in models
            if response in support["responses"] and any(abs(delay-age) <= tolerance
               for age in support["ranges"][response]["age_ms"])]


def review(stream, models):
    result = fit.evaluate(stream)
    result.update(notice=NOTICE, exact=overlap(result["support"], models, 0),
                  within_5ms=overlap(result["support"], models, 5))
    return result


def display(result):
    print(result["source"])
    print(NOTICE)
    print("Blade mark error in apparent mm on each record before its update.")
    print("Drop   Marks   Rigid   Tuned lag   Frozen   Carry    Memory for next drop")
    def number(x):
        return f"{x:.2f}" if x is not None else "-"
    for i, row in enumerate(result["offers"],1):
        status = row["after"]["status"] if row["eligible"] else "skip ("+", ".join(row["reasons"])+")"
        print(f"{i:4} {row['compared']:7} {number(row['rigid']):>7} "
              f"{number(row['rigid_fitted']):>11} {number(row['frozen']):>8} "
              f"{number(row['carried']):>7}    {status}")
    def total(key):
        return sum(r[key] for r in result["offers"])

    counts = [sum(r["axes_moved"][k] for r in result["offers"]) for k in range(5)]
    print(f"Of {total('retained')} retained targets with feedback, movement counts by joint")
    print("  pan, shoulder, elbow, wrist flex, roll", *counts)
    if total("quiet_pairs"):
        print(f"Face marks shifted at least 1 apparent mm on {total('apparent_motion')} of "
              f"{total('quiet_pairs')} pairs bracketed by quiet readings.")
    else:
        print("No face pairs fully bracketed by quiet encoder and reference readings.")
    status = result["support"]
    print(f"{result['updates']} usable records. Simulation comparison is {status['status']}.")
    for k, bounds in status.get("ranges", {}).items():
        print(f"  {k}  compatible ages in ms", *bounds["age_ms"])
    if result["within_5ms"] is not None:
        print("CL2048 matches by response and age within 5 ms only", result["within_5ms"])
        print("These matches do not identify the ball or contact law.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("mode", choices=("demo", "review"))
    parser.add_argument("names", nargs="*")
    parser.add_argument("--json", action="store_true", help="Print summary numbers")
    args = parser.parse_args()
    if (args.mode == "demo") == bool(args.names):
        parser.error("Use demo alone or review followed by local .json filenames in order.")
    try:
        demo, models = contents(sys.argv[0])
        if args.mode == "demo":
            result = review(demo, models)
            result["source"] = "CL2049 simulated recordings"
        else:
            stream = records(args.names)
            first = next(stream)
            result = review(chain((first,), stream), models)
            result["source"] = "Synthetic Ready copies" if first.get("synthetic") else "Local Ready copies"
    except (ValueError, OSError, BadZipFile) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, allow_nan=False, sort_keys=True, separators=(",", ":")))
    else:
        display(result)
    return 0
