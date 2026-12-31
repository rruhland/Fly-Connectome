"""Post hoc. Freeze between-offer updates when the test event is late."""
import argparse
from dataclasses import asdict
import gzip
import json
from time import process_time

from .clear_release97_panel import ROOT, ROLES, base, clock, encode, test_offer
from .clear_release97_score import validate, summary, contrast


def differences(a, b):
    assert a["start"] == b["start"]
    left = clock.reader.parse(a["record"]).steps
    right = clock.reader.parse(b["record"]).steps
    for i, (x, y) in enumerate(zip(left, right)):
        assert x.observation == y.observation
        if x.receipt is not None and y.receipt is not None and x.receipt.issued != y.receipt.issued:
            changed = any(s.observation.q != t.observation.q and s.observation.time == t.observation.time
                          for s, t in zip(left[i+1:], right[i+1:]))
            return dict(read=i+1, measured=changed)
        assert x.receipt == y.receipt
    assert len(left) == len(right) and a["dense_hash"] == b["dense_hash"]
    return None


def study(mode, model, record):
    updates, frozen, changes = [], [], []
    for i in range(base.ROOMS[mode]):
        params, camera, _ = base.source.play.practice.prepare(mode+"-same", i)
        source = json.load(gzip.open(ROOT/f"{mode}-{i}.json.gz"))["groups"]["late"]
        before = initial = clock.Curve()
        saved = []
        for j, (p, a) in enumerate(zip(params, source, strict=True)):
            b, _ = test_offer(p, camera(j), j, model, initial, ROLES["late"])
            b.update(before=asdict(initial), after=asdict(initial))
            b = json.loads(encode(b))  # Audit the serialized representation used by the main study.
            saved.append(b)
            before, sa = validate(p, a, "late", model, before)
            _, sb = validate(p, b, "late", model, initial, freeze=True)
            updates.append(dict(sa, room=i, offer=j))
            frozen.append(dict(sb, room=i, offer=j))
            if d := differences(a, b):
                assert j > 0 and a["before"]["count"] > 0
                changes.append(dict(d, room=i, offer=j))
        payload = encode(saved)
        path = ROOT/f"late-frozen-{mode}-{i}.json.gz"
        if record and not path.exists():
            with path.open("xb") as out:
                out.write(gzip.compress(payload, mtime=0))
        assert gzip.decompress(path.read_bytes()) == payload
        print(mode, i, flush=True)
    assert summary(updates) == json.loads((ROOT/"summary.json").read_bytes())[mode]["arms"]["late"]
    return dict(frozen=summary(frozen), paired=contrast(updates, frozen), changes=changes)


def main():
    import cv2
    cv2.setNumThreads(1)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--record", action="store_true")
    args = ap.parse_args()
    if not __debug__:
        ap.error("Need assertions")
    start = process_time()
    model = base.settings()
    results = {mode: study(mode, model, args.record) for mode in base.ROOMS}
    dest = ROOT/"followup.json"
    payload = (json.dumps(results, allow_nan=False, sort_keys=True, indent=2)+"\n").encode()
    if args.record and not dest.exists():
        with dest.open("xb") as f:
            f.write(payload)
    assert dest.read_bytes() == payload
    print("CPU", round(process_time()-start, 3))


if __name__ == "__main__":
    main()
