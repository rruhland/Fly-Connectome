"""Timing of completed exchanges. See artifacts/tt1190_human_cadence/README.md."""
import gzip
import hashlib
import json
from pathlib import Path
import re
from statistics import quantiles
from urllib.request import urlopen

REVISION = "36471a76b969a0340df59258a813bf8214e68e7c"
BASE = f"https://raw.githubusercontent.com/moamal01/table_tennis_data/{REVISION}"
FPS = 120
STROKE = re.compile(r"(left|right)_(forehand|backhand)_(loop|block|push|flick|lob|smash|chop)")


def human_windows(events):
    """Yield overlapping A B A B windows with one bounce per leg."""
    hits, bounces = [], []
    for frame, label in sorted((int(k), v) for k, v in events.items()):
        if label == "net":
            continue
        if label == "bounce":
            bounces.append(frame)
            continue
        stroke = STROKE.fullmatch(label.split()[0])
        if not stroke:
            # Includes serves, end-of-point labels and unknown events.
            hits, bounces = [], []
            continue
        side, hand, technique = stroke.groups()
        if hits and (hits[-1][1] == side or len(bounces) != 1):
            hits = []
        hits.append((frame, side, hand, technique, bounces[0] if bounces else None))
        bounces = []
        if len(hits) == 4:
            a, b, c, d = hits
            yield dict(
                same_side_s=(c[0] - a[0]) / FPS,
                reply_s=(d[0] - c[0]) / FPS,
                after_bounce_s=(d[0] - d[4]) / FPS,
                reply_time_change_s=abs((d[0] - c[0]) - (b[0] - a[0])) / FPS,
                hand_switch=a[2] != c[2],
                technique_switch=a[3] != c[3],
            )
            hits.pop(0)


def simulation_windows(game):
    if not game["complete"]:
        raise ValueError("Incomplete simulation")
    for point in game["points"]:
        rows = point["placements"]["delivered"]
        for first, second in zip(rows, rows[1:]):
            if not first["near_contact"] or not second["near_contact"]:
                continue
            a, b = first["far_contact"]["time"], first["near_contact"]["time"]
            c, d = second["far_contact"]["time"], second["near_contact"]["time"]
            bounce = second["near_bounce"]["time"]
            if not a < first["near_bounce"]["time"] < b < c < bounce < d:
                raise ValueError("Unexpected contact order")
            yield dict(same_side_s=c - a, reply_s=d - c, after_bounce_s=d - bounce,
                       reply_time_change_s=abs((d - c) - (b - a)))


def summarize(rows):
    result = dict(windows=len(rows))
    for key in ("same_side_s", "reply_s", "after_bounce_s", "reply_time_change_s"):
        cuts = quantiles([r[key] for r in rows], n=10, method="inclusive")
        result[key] = [round(cuts[i], 5) for i in (0, 4, 8)]
    return result


def main():
    human, simulation, sources = [], [], {}
    for i in range(1, 6):
        path = f"data/raw/game_data/train/game_{i}.json"
        with urlopen(f"{BASE}/{path}", timeout=20) as response:
            raw = response.read()
        windows = list(human_windows(json.loads(raw)))
        sources[path] = dict(sha256=hashlib.sha256(raw).hexdigest(), **summarize(windows))
        human.extend(windows)

    files = sorted(Path("artifacts/tt905_confirmation").glob("carry-??.json.gz"))
    if len(files) != 48:
        raise ValueError("Expected all 48 TT905 carry sessions")
    digest = hashlib.sha256()
    for path in files:
        raw = path.read_bytes()
        digest.update(raw)
        simulation.extend(simulation_windows(json.loads(gzip.decompress(raw))))
    results = dict(
        revision=REVISION, fps=FPS, human_sources=sources, percentiles=[10, 50, 90],
        human=summarize(human),
        human_forehand_backhand_changes=sum(r["hand_switch"] for r in human),
        human_technique_changes=sum(r["technique_switch"] for r in human),
        human_when_technique_changes=summarize([r for r in human if r["technique_switch"]]),
        tt905_concatenated_sha256=digest.hexdigest(), tt905=summarize(simulation),
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
