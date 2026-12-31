"""Review copied Ready v3 evidence offline. No motion, camera or network connection."""
import argparse
from base64 import b64encode
import json
from math import isfinite, tau
import os
from pathlib import Path
import re
import sys
import zlib
from zipfile import BadZipFile, ZipFile
from io import BytesIO

if __package__:
    from . import field_receipts as reader
else:
    import field_receipts as reader

NOTICE = ("Offline review only. Neither a camera nor a timestamp proves that the ball was free "
          "or the path was clear. No permission to move. Keep copies and pages private.")


def require(test):
    if not test:
        raise ValueError("Unexpected local input")


def local(name, suffix):
    require(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,230}\."+suffix, name, re.IGNORECASE | re.ASCII))
    require(not re.fullmatch(r"CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9]", name.split(".")[0].upper()))
    path = Path(name)
    require(not path.is_symlink())
    return path


def relative(t, origin):
    return round((t-origin)*1000., 4) if t is not None else None


def timing(record, received=None):
    """The hand signal, if supplied, must be delivered on the SAME host clock."""
    attempt = reader.parse(record)
    exchanges = record["exchanges"]
    active = record["active"]
    require(active is not None)
    first = next(e for e in exchanges if e["sampled"] >= active)
    require(first["sampled"] == active)
    changed = next((e for e in exchanges if e["issued"] != e["ref"]), None)
    sampled = next((s.observation.since_activation for s in attempt.steps
                    if s.observation.valid and s.observation.active and
                    any(abs(x-y) >= .5*tau/4096 for x, y in zip(s.observation.q, first["q"][:5]))), None)
    synthetic = record.get("synthetic", False)
    require(type(synthetic) is bool)
    evidence = {"status": "No independent event supplied"}
    if received is not None:
        require(type(received) in (float, int) and isfinite(received) and
                exchanges[0]["sampled"] <= received <= exchanges[-1]["ack"])
        next_read = next((e["sampled"] for e in exchanges if e["sampled"] >= received), None)
        status = ("Reported event by activation read" if received <= active else
                  "Activation preceded reported event")
        evidence = dict(status=status, received_ms=relative(received, active),
                        read_ms=relative(next_read, active))
    return dict(synthetic=synthetic, waiting=sum(e["sampled"] < active for e in exchanges),
                write_ms=relative(changed["before_write"], active) if changed else None,
                ack_ms=relative(changed["ack"], active) if changed else None,
                encoder_ms=relative(sampled, 0.), reported_event=evidence,
                unpaired=attempt.unpaired, issues=list(attempt.reasons), notice=NOTICE)


def cameras(record, z, *, pixels=False):
    """Link frames by exact recorded stamps, including missing and repeated marks."""
    active = record["active"]
    require(active is not None)
    names = z.namelist()
    require(1 <= len(names) <= 441 and len(names) == len(set(names)) and
            "frames.json" in names and all(m.compress_type in (0, 8) and
            0 < m.file_size <= 2**20 and not m.flag_bits & 1 for m in z.infolist()) and
            sum(m.file_size for m in z.infolist()) <= 64*2**20)
    meta = json.loads(z.read("frames.json"), object_pairs_hook=reader._unique, parse_constant=reader._num)
    require(set(meta) == {"active", "table", "wrist"} and reader._num(meta["active"]) == active)
    reads = {e["sampled"] for e in record["exchanges"]}
    links = {"table": {}, "wrist": {}}
    for s, w in zip(record["samples"], record["onset"]["wrist"], strict=True):
        if s["sampled"] in reads:
            links["table"][s["stamp"]] = s["sampled"]
            if w is not None:
                links["wrist"].setdefault(w[0], s["sampled"])
    allowed = {"frames.json"}
    result = {}
    for k in links:
        rows = meta[k]
        require(isinstance(rows, list) and len(rows) <= 220)
        frames = []
        last = None
        for i, f in enumerate(rows):
            key = f"{k}/{i:03}.jpg"
            stamp = reader._num(f["stamp"])
            require(f["key"] == key and set(f) == {"stamp", "key"} and key in names
                    and active-.60 <= stamp <= active+6.5 and (last is None or last < stamp))
            allowed.add(key)
            last = stamp
            image = z.read(key)
            require(image.startswith(b"\xff\xd8\xff") and image.endswith(b"\xff\xd9"))
            item = dict(stamp=relative(stamp, active), read=relative(links[k].get(stamp), active),
                        by_activation=stamp in links[k] and links[k][stamp] <= active)
            if pixels:
                item["jpeg"] = b64encode(image).decode("ascii")
            frames.append(item)
        # A stream with no matching logged mark is unlinked, even if the
        # archive has a matching active time. Never let it stand in for a pair.
        result[k] = frames
    require(allowed == set(names) and any(f["read"] is not None for f in result["table"]))
    return result


def summarize(views):
    return {k: dict(frames=len(rows), linked=sum(f["read"] is not None for f in rows),
                    read_by_activation=sum(f["by_activation"] for f in rows))
            for k, rows in views.items()}


def encode(obj):
    return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":"))


def page(path, template, report, views):
    data = encode(dict(report=report, views=views)).replace("<", r"\u003c")
    payload = template.replace("/*PAYLOAD*/", data)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
    with os.fdopen(fd, "wb") as out:
        out.write(payload.encode("utf8"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("mode", choices=("demo", "review"))
    ap.add_argument("record", nargs="?", help="Local numeric copy, e.g. sample.json")
    ap.add_argument("--clip", help="Optional same-stem saved clip, e.g. sample.zip")
    ap.add_argument("--page", help="Create a NEW private HTML page for local clip review")
    ap.add_argument("--received", type=float, help="Independent event delivery in the same host clock, seconds")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    if args.mode == "demo" and (args.record or args.clip or args.received is not None):
        ap.error("Demo uses the included synthetic record and clip alone")
    if args.mode == "review" and (not args.record or args.page and not args.clip):
        ap.error("Supply a local record and include its clip if requesting a page")
    try:
        with ZipFile(sys.argv[0]) as app:
            template = app.read("page.html").decode("utf8")
            if args.mode == "demo":
                record = json.loads(app.read("demo.json"))
                clip = BytesIO(app.read("demo.zip"))
            else:
                path = local(args.record, "json")
                record = reader.load(path)
                clip = local(args.clip, "zip") if args.clip else None
                if clip:
                    require(clip.stem == path.stem and clip.is_file() and clip.stat().st_size <= 65*2**20)
        report = timing(record, args.received)
        if clip:
            with ZipFile(clip) as archive:
                views = cameras(record, archive, pixels=bool(args.page))
            report["clips"] = summarize(views)
            if args.page:
                page(local(args.page, "html"), template, report, views)
    except FileExistsError:
        ap.error("Refusing to replace an existing page")
    except (ArithmeticError, AttributeError, BadZipFile, IndexError, KeyError, OSError, RuntimeError,
            StopIteration, TypeError, ValueError, zlib.error):
        ap.error("Check the local filenames, activated Ready v3 record, event clock and exact matching clip")
    if args.json:
        print(encode(report))
        return
    print(NOTICE)
    print("Synthetic example" if report["synthetic"] else "Local copy")
    print("Host times in ms from the activation read. Exposure age is unknown.")
    print("Waiting reads", report["waiting"])
    for key, label in (("write_ms", "Before first changed write"), ("ack_ms", "Acknowledgment"),
                       ("encoder_ms", "First subsequent encoder difference")):
        print(label, report[key] if report[key] is not None else "unavailable")
    signal = report["reported_event"]
    print(signal["status"])
    if "received_ms" in signal:
        print("Delivery", signal["received_ms"], "Next recorded read", signal["read_ms"])
    for key, c in report.get("clips", {}).items():
        print(key, "frames", c["frames"], "linked", c["linked"], "read by activation", c["read_by_activation"])
    if report["issues"]:
        print("Check", ", ".join(report["issues"]))
    if args.page:
        print("Private page created. Open it locally for frame review.")


if __name__ == "__main__":
    main()
