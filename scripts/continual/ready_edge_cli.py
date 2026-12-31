"""Review saved numeric Ready v3 copies offline. This program cannot send movement."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from zipfile import BadZipFile, ZipFile

from . import field_receipts as reader
from . import ready_edge_replay as analysis
from .ready_edge_memory import Curve

NOTICE = ("Offline replay only. Logged motion follows the actual receipts. "
          "Alternative proposals cannot establish contact, safety or readiness.")
FILES = frozenset({"manifest.json", "__main__.py", "settings.json", "demo.json", "grades.json",
                   *("edge/"+s+".py" for s in ("__init__", "field_receipts", "field_session",
                      "field_vision", "edge_return_session", "release_optics", "ready_kit_motor",
                      "ready_edge", "ready_edge_memory", "ready_edge_replay", "ready_edge_cli"))})


def checked(archive):
    """Check the fixed members of the program itself. Never extract members."""
    info = archive.infolist()
    if (set(archive.namelist()) != FILES or len(info) != len(FILES)
            or any(item.file_size > 4*1024**2 for item in info)):
        raise ValueError("Unexpected program contents")
    manifest = json.loads(archive.read("manifest.json"))
    if set(manifest) != FILES-{"manifest.json"}:
        raise ValueError("Incomplete program")
    for name, checksum in manifest.items():
        if sha256(archive.read(name)).hexdigest() != checksum:
            raise ValueError("Program contents changed")
    return json.loads(archive.read("settings.json"))


def demo(archive, settings):
    histories = []
    for tapes in json.loads(archive.read("demo.json")):
        memory = Curve()
        offers = []
        for tape in tapes:
            row = analysis.replay(tape["record"], settings, memory, idle_tilt=tape["tilt"])
            analysis.verify_match(row)
            memory = row.next_memory
            offers.append(analysis.report(row))
        histories.append(dict(offers=offers, updates=memory.count))
    # Only the matching simulated trajectory has a grade. The shared-read
    # frozen and angle comparisons have no assigned contacts or outcomes.
    for history, labels in zip(histories, json.loads(archive.read("grades.json")), strict=True):
        history.update(mode=labels["mode"], group=labels["group"])
        for offer, score in zip(history["offers"], labels["scores"], strict=True):
            offer.update(simulation=score)
    return dict(source="CL1992 simulation replays", notice=NOTICE, histories=histories)


def _local(name):
    # Deny absolute and relative paths, special files, links and DOS devices.
    if (not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,239}\.[Jj][Ss][Oo][Nn]", name)
            or re.fullmatch(r"CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9]", name.split(".")[0].upper())):
        raise ValueError("Use plain local JSON filenames")
    return reader.load(Path(name))


def review(names, settings):
    if not names:
        raise ValueError("Provide chronological Ready v3 JSON copies")
    memory = Curve()
    last = synthetic = None
    offers = []
    for number, name in enumerate(names, 1):
        try:
            record = _local(name)
            flag = record.get("synthetic", False)
            if type(flag) is not bool or (synthetic is not None and flag != synthetic):
                raise ValueError("Inconsistent recording type")
            synthetic = flag
            if last is not None and record["exchanges"][0]["start"] <= last:
                raise ValueError("Overlapping records")
            row = analysis.replay(record, settings, memory)
            offers.append(analysis.report(row))
            last = max(record["exchanges"][-1]["ack"],
                       (record.get("terminal_feedback") or {}).get("sampled", -float("inf")),
                       (record["samples"][-1]["sampled"] if record["samples"] else -float("inf")))
            memory = row.next_memory
        except (ValueError, TypeError, AttributeError, IndexError, KeyError, RecursionError, ArithmeticError):
            raise ValueError(f"Record {number} failed validation. Use plain local .json filenames "
                             "in chronological order from one strict Ready v3 session.") from None
    return dict(source="Synthetic Ready examples" if synthetic else "Local Ready copies",
                notice=NOTICE, offers=offers, updates=memory.count)


def _table(result):
    print("Drop  Shared   Changed vs frozen   Memory for next drop")
    for i, offer in enumerate(result["offers"], 1):
        status = "updated" if offer["learned"] else "unchanged ("+", ".join(offer["reasons"])+")"
        print(f"{i:4d}  {offer['shared_reads']:6d}  {offer['changed_from_frozen']:18d}   {status}")
    print(result["updates"], "updates")
    if "mode" in result:
        scores = [o["simulation"]["power"] for o in result["offers"]]
        print("Powered returns on matched simulated offers only", *scores)
    else:
        first = next(((i, o["first_difference"]) for i, o in enumerate(result["offers"], 1)
                      if o["first_difference"]), None)
        if first:
            i, fields = first
            print(f"First rounded difference on drop {i}, read {fields['read']}, "
                  f"{fields['elapsed_ms']} ms after initial feedback.")
            print("Shoulder lift, elbow flex, wrist flex in nominal counts")
            for key in ("carry", "frozen", "observed_issue", "measured_next"):
                print(f"  {key:18}", fields[key])
        print("No recorded idle angle. Changed reads at assumed -1.5 and +1.5 degrees")
        print(*(sum(o["tilt_sensitivity"][k] for o in result["offers"]) for k in ("minus", "plus")))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("mode", choices=("demo", "review"))
    parser.add_argument("names", nargs="*", help="Chronological .json copies in this folder")
    parser.add_argument("--json", action="store_true", help="Print numeric review results")
    args = parser.parse_args()
    if (args.mode == "demo") == bool(args.names):
        parser.error("Use demo alone, or review followed by local .json filenames in order.")
    try:
        with ZipFile(sys.argv[0]) as archive:
            settings = checked(archive)
            result = demo(archive, settings) if args.mode == "demo" else review(args.names, settings)
    except (ValueError, BadZipFile, OSError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, allow_nan=False, sort_keys=True, separators=(",", ":")))
    else:
        print(result["source"])
        print(NOTICE)
        print("Shared and changed count reads with both proposals enabled.")
        if "histories" in result:
            for entry in result["histories"]:
                print()
                print(entry["group"], "with idle angle" if entry["mode"] == "sense" else "without idle angle")
                _table(entry)
        else:
            _table(result)
    return 0
