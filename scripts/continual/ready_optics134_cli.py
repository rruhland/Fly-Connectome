"""Examine paired marks, camera completion and host timing on saved v3 copies."""
import argparse
from io import BytesIO
import json
import sys
from zipfile import ZipFile, BadZipFile
import zlib

from . import ready_optics134 as optics
from .clear_release97_review import local, require


def copies(args):
    if args.mode == "demo":
        with ZipFile(sys.argv[0]) as app:
            return json.loads(app.read("example.json")), BytesIO(app.read("example.zip"))
    path = local(args.record, "json")
    clip = None
    if args.clip:
        clip = local(args.clip, "zip")
        require(clip.stem == path.stem and clip.is_file() and clip.stat().st_size <= 65*2**20)
    return optics.reader.load(path), clip


def show(data):
    def value(n):
        return "unavailable" if n is None else str(round(n, 2))
    print(data["notice"])
    print("Synthetic example" if data["synthetic"] else "Local copy")
    print("Host ms from", data["origin"]+". Shutter midpoint is unknown.")
    print(data["examined"], "examined reads,", data["side_samples"], "side samples,",
          data["wrist_unique"], "distinct wrist marks,", data["wrist_reused"], "reuses.")
    clocks = data["timing_ms"]
    print("First changed write", value(clocks["write"]), "ack", value(clocks["acknowledgment"]),
          "first later encoder difference", value(clocks["first_encoder_difference"]))
    print("Median side processing completion to read", value(clocks["median_side_done_to_read"]))
    if "clip" in data:
        clip = data["clip"]
        print(clip["notice"])
        for k in ("table", "wrist"):
            c = clip[k]
            print(k, c["linked"], "of", c["frames"], "frames linked to a read,",
                  c["read_by_activation"], "by activation.")
        if clip["missing_registration"]:
            print(clip["missing_registration"], "side samples lack usable registration metadata.")
    print("Paired descent candidates", data["paired_descent"])
    print(data["reversal"])
    for e in data["events"]:
        print(" ", e["kind"], "at read", e["read"], "time", value(e["time_ms"]), "·", e["status"])
        print("   Side stamp / done", value(e["side_ms"]), "/", value(e["side_done_ms"]),
              "wrist stamp / done", value(e["wrist_ms"]), "/", value(e["wrist_done_ms"]))
        if "image" in e:
            print("   JPEG evidence", e["image"]["result"], e["image"].get("reason", ""))
    if not any("image" in e for e in data["events"]):
        print("No pixel comparison made.")
    if any(e["status"] == "after changed write" for e in data["events"]):
        print("Later observations may depend on the motion already issued.")
    if data["first_unusable_read"] is not None:
        print("Optical replay stopped after interrupted feedback.")
    if data["unpaired"]:
        print("Excluded", data["unpaired"], "unpaired samples.")
    if data["issues"]:
        print("Record issues", ", ".join(data["issues"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("mode", choices=("demo", "review"), help="Synthetic pair or a copied record")
    parser.add_argument("record", nargs="?", help="Plain local filename, e.g. 001.json")
    parser.add_argument("--clip", help="Optional matching DropClips copy, e.g. 001.zip")
    parser.add_argument("--images", action="store_true", help="Check exact JPEG slots using installed NumPy and OpenCV")
    parser.add_argument("--json", action="store_true", help="Include the timestamp timeline without pixels or joint values")
    args = parser.parse_args()
    if args.mode == "demo" and (args.record or args.clip):
        parser.error("Demo uses the bundled example alone")
    if args.mode == "review" and (not args.record or args.images and not args.clip):
        parser.error("Local review needs a numeric record. Image comparison also needs --clip.")
    failures = (ArithmeticError, AttributeError, BadZipFile, IndexError, KeyError, OSError, RuntimeError,
                StopIteration, TypeError, ValueError, zlib.error)
    if args.images:
        try:
            import cv2
            import numpy
            cv2.setNumThreads(1)
            failures += (cv2.error, numpy.linalg.LinAlgError)
        except (ImportError, OSError):
            parser.error("Image comparison needs installed NumPy and OpenCV. Omit --images for timing alone.")
    try:
        record, clip = copies(args)
        if clip is None:
            outcome = optics.review(record)
        else:
            with ZipFile(clip) as archive:
                outcome = optics.review(record, archive, pixels=args.images)
    except failures:
        parser.error("Check plain filenames, v3 format, clocks and matching clip. No result for this input.")
    if args.json:
        print(json.dumps(outcome, allow_nan=False, sort_keys=True, separators=(",", ":")))
    else:
        show(outcome)
