"""CL1611. Summarize recorded Ready drops without connecting to a device."""
import argparse
from html import escape
import json
from math import degrees
from pathlib import Path
import sys

import numpy as np

from .ready_receipts import COUNT, NOTICE, Session


def after_cut(reads):
    """Peak absolute pitch encoder change from the first unsupported read."""
    if len(reads) < 2:
        return None
    base = reads[0]["q"][1:4]
    return round(max(abs(degrees(q-a)) for row in reads[1:4]
                     for q, a in zip(row["q"][1:4], base, strict=True)), 3)


class Review:
    def __init__(self):
        self.updating = Session()
        self.frozen = Session(learn=False)

    def read(self, data):
        fixed, _ = self.frozen.replay(data)
        result, _ = self.updating.replay(data)
        learned = result["comparisons"]
        prior = fixed["comparisons"]
        if [x["i"] for x in learned] != [x["i"] for x in prior]:
            raise ValueError("Review clocks disagree")
        changed = [x["i"] for x, y in zip(learned, prior, strict=True) if x["delta"] != y["delta"]]
        n = result["completed"]
        row = dict(lesson=result["lesson"], completed=n, cut=result.get("cut", 0),
                   fault=result.get("fault"), loss=result.get("reason"),
                   observed=len(learned), learned_changes=len(changed),
                   same=sum(p["delta"] == p["issued"] for p in learned),
                   limited=result.get("limited", 0), tail=result.get("terminal_frames", 0),
                   excluded=result.get("excluded", 0), opening=None, motion=None,
                   loss_ms=None, first_change=None, envelope=result.get("envelope"))
        if result.get("fault") == "interrupted or unknown ending" and (
                "interval_fault" in data["summary"] or data["summary"].get("end") == "Timing discontinuity"):
            row["fault"] = "timing discontinuity"
        if not n:
            return row
        t0 = data["active"]
        log = [r for r in data["exchanges"] if r["sampled"] >= t0][:n]
        def elapsed(i):
            return round(1000*(log[i]["sampled"]-t0))
        start = log[0]
        row["opening"] = round(max(abs(x-y) for x,y in zip(start["ref"][1:4],
                                  start["issued"][1:4], strict=True)) / COUNT, 2)
        if row["cut"] < n:
            row["motion"] = after_cut(log[row["cut"]:])
            row["loss_ms"] = elapsed(row["cut"])
        if changed:
            row["first_change"] = elapsed(changed[0])
        return row


def notes(row):
    out = []
    if row["loss"]:
        out.append(f'{row["loss"]} at {row["loss_ms"]} ms')
    if row["motion"] is not None:
        out.append(f'{row["motion"]:.3f}° later encoder motion')
    if row["first_change"] is not None:
        out.append(f'first difference at {row["first_change"]} ms')
    if row["tail"]:
        noun = "frame" if row["tail"] == 1 else "frames"
        out.append(f'{row["tail"]} terminal {noun} excluded')
    if row["excluded"]:
        out.append(f'{row["excluded"]} outside model range')
    if row["envelope"] is False:
        out.append("no recorded limits")
    if row["opening"] is not None and row["opening"] > 8:
        out.append("opening exceeds practiced step")
    if row["fault"]:
        out.append(row["fault"])
    return " · ".join(out)


HEADERS = ("Drop", "Memory", "Supported / reads", "Opening", "Compared", "Limited",
           "Match", "Changed", "Observations")


def table(rows):
    for i, row in enumerate(rows, 1):
        opening = "—" if row["opening"] is None else f'{row["opening"]:g}'
        yield (str(i), row["lesson"], f'{row["cut"]} / {row["completed"]}', opening,
               str(row["observed"]), str(row["limited"]), str(row["same"]),
               str(row["learned_changes"]), notes(row))


LEGEND = (
    "Each comparison uses the three pitch joints. Opening is the largest recorded first step "
    "in nominal encoder counts. The practiced step limit is eight.",
    "Support ends at the first missing, unknown or stale side position or logged hold. "
    "No wrist fallback is assumed. Later encoder motion spans up to three further readings.",
    "Compared counts decisions before that cutoff. Limited counts proposals changed by the "
    "recorded travel bounds. Match counts agreement with the logged increment.",
    "Changed counts decisions that differ when arm learning is frozen on the same recorded history. "
    "Learning uses actual past receipts. More differences or matches do not demonstrate better bouncing.")


def html(rows):
    def cells(tag, fields):
        return "<tr>"+"".join(f"<{tag}>{escape(value)}</{tag}>" for value in fields)+"</tr>"
    body = "".join(cells("td", row) for row in table(rows))
    info = "".join(f"<p>{escape(text)}</p>" for text in LEGEND)
    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Ready drop review</title>
<style>
body {{ margin: 4vw auto; max-width: 1160px; font: 16px/1.45 system-ui; padding: 0 18px; color: #1f3435 }}
h1 {{ margin-bottom: 4px }} p {{ max-width: 82ch }} section {{ overflow-x: auto; margin: 2rem 0 }}
table {{ border-collapse: collapse; font-size: 14px; font-variant-numeric: tabular-nums }}
th,td {{ padding: .8em; text-align: left; border-bottom: 1px solid #c3d4d2 }}
th {{ background: #104d4b; color: white; white-space: nowrap }}
td:last-child {{ min-width: 18em }} tbody tr:nth-child(even) {{ background: #edf5f4 }}
strong {{ color: #146864 }} @media print {{ section {{ overflow: visible }} table {{ font-size: 10px }} }}
</style>
<main><strong>SO-101 / Offline review</strong><h1>Ready drops</h1><p>{escape(NOTICE)}</p>
<section><table><thead>{cells("th", HEADERS)}</thead><tbody>{body}</tbody></table></section>
<h2>Reading the columns</h2>{info}</main></html>"""


def main():
    parser = argparse.ArgumentParser(description=NOTICE)
    parser.add_argument("folder", type=Path, help="One time-ordered folder of numeric Ready v3 drops")
    parser.add_argument("--html", action="store_true", help="Print a standalone HTML page to stdout.")
    args = parser.parse_args()
    session = Review()
    rows = []
    try:
        paths = sorted(args.folder.glob("*.json"))
        if not paths:
            parser.error("No JSON records found. Choose a folder of Ready drops.")
        for path in paths:
            rows.append(session.read(json.loads(path.read_bytes())))
    except json.JSONDecodeError:
        parser.error(f"Record {len(rows)+1} has invalid JSON")
    except (OSError, KeyError, TypeError, IndexError, AttributeError, OverflowError,
            ValueError, np.linalg.LinAlgError) as exc:
        # Never include paths, calibration or raw values from a private record.
        parser.error(f"Record {len(rows)+1} failed validation ({type(exc).__name__}). "
                     "Check Ready v3 fields, processing times, receipt continuity and ordering.")
    if args.html:
        sys.stdout.buffer.write((html(rows)+"\n").encode("utf-8"))
    else:
        print(NOTICE)
        for item in [HEADERS, *table(rows)]:
            print(" | ".join(item))
        print(*LEGEND, sep="\n")


if __name__ == "__main__":
    main()
