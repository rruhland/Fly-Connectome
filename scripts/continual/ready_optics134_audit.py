"""Cross-check optical event timing from archived public marks alone."""
from collections import Counter
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time

from . import ready_optics134 as eye

ROOT = Path("artifacts/cl2134_ready_optics")
PRIOR = Path("artifacts/cl2111_reversal")
SOURCES = Path("artifacts/cl2130_power_practice")
CLOCK = Path("artifacts/cl2132_clock_power")
EXAMPLES = [Path("artifacts/cl1952_field_receipts/example")/f"{i:03}.json" for i in range(1,4)]


def save(name, data, recording):
    path = ROOT/name
    if recording and not path.exists():
        with path.open("xb") as out:
            out.write(data)
    assert path.read_bytes() == data, name


def pins(sources):
    root = Path.cwd()
    paths = {Path(p).resolve().relative_to(root) for p in sources}
    return "".join(f"{sha256(p.read_bytes()).hexdigest()}  {p}\n" for p in sorted(paths)).encode()


def check(packets, expected, counter):
    normal, omitted = eye.Cues(), eye.Cues()
    for t, blade, frames in packets:
        normal.see(t, blade, frames)
        omitted.see(t, blade, tuple(replace(f, wrist=None, wrist_stamp=None,
                     wrist_processed=None, wrist_repeated=False) for f in frames))
    assert normal.turn == expected and omitted.turn is None
    counter.update(offers=1, reads=normal.read, turns=int(bool(normal.turn)),
                   missing_wrist_turns=int(bool(omitted.turn)))
    return normal


def main():
    if not __debug__:
        raise ValueError("Use assertions")
    recording = sys.argv[1:] == ["--record"]
    start = process_time()
    deps = {ROOT/"PROTOCOL.md", Path(__file__), *EXAMPLES}
    deps.update(Path(m.__file__) for m in (eye, eye.reader, eye.field_session,
                      eye.field_vision, eye.release_optics, eye.reversal111))
    def load(path):
        deps.add(path)
        return json.loads(gzip.decompress(path.read_bytes()))
    groups = {}
    def count(k):
        return groups.setdefault(k, Counter())
    for src in (PRIOR, SOURCES):
        for path in sorted((*src.glob("height-*.json.gz"), *src.glob("mjpg-*.json.gz"),
                            *src.glob("pixels.json.gz"))):
            key = src.name[:6]+"-"+("rendered" if "height" not in path.name else path.name.split(".")[0])
            for row in load(path)["groups"]["carry"]:
                packets = [(r[0], r[3], tuple(eye.reader.Frame(**f) for f in r[4])) for r in row["log"]]
                c = check(packets, row["turn"], count(key))
                assert bool(c.turn) == row["active"]
                if c.turn:
                    assert packets[row["start"]][0] == c.turn[0]
    for row in load(PRIOR/"hands.json.gz")["rows"]:
        packets = [(r["t"], r["blade"], tuple(eye.reader.Frame(**f) for f in r["frames"]))
                   for r in row["log"]]
        check(packets, row["fixed"][1], count("hands-"+row["scene"]))
    for name in ("ordinary", "higher", "paced", "delayed"):
        group = count("v3-"+name)
        for i in range(8):
            for trial in load(CLOCK/f"{name}-{i}.json.gz")["trials"]:
                entry = trial["roles"]["carry"]
                record = trial["paths"][entry["index"]]["record"]
                if record is None:
                    group["unavailable"] += 1
                    assert entry["cue"] is None
                    continue
                attempt = eye.reader.parse(record)
                stream, stop = eye.watches(attempt)
                observed = check([(o.time, o.blade, o.frames) for o in stream], entry["cue"], group)
                t = next((o.time for o in stream if o.active), None)
                assert (observed.turn[0] if observed.turn else None) == t
    for path in EXAMPLES:
        attempt = eye.reader.read(path)
        stream, stop = eye.watches(attempt)
        c, events = eye.scan(stream)
        outcome = eye.describe(attempt, c, events, stop)
        result = count("public-v3")
        result.update(offers=1, reads=c.read, turns=int(bool(c.turn)))
        result.update(e["status"] for e in outcome["events"] if e["kind"] == "reversal")
    save("inputs.sha256", pins(deps), recording)
    save("numeric.json", (json.dumps(groups, sort_keys=True, indent=2)+"\n").encode(), recording)
    print(json.dumps(groups))
    print("CPU", round(process_time()-start, 3))


if __name__=="__main__":
    main()
