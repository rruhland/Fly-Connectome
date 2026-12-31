"""Audit the difference between a missing mark, a missing copy and an idle read."""
from io import BytesIO
import json
from pathlib import Path
import sys
from time import process_time
from zipfile import ZipFile

from .ready_optics134_audit import ROOT, EXAMPLES, eye, pins, save

PRIOR = Path("artifacts/cl2097_clear_release/clear-release.pyz")


def load():
    return json.loads((ROOT/"demo.json").read_bytes())


def alter(mode):
    """Mutate only a public synthetic copy in memory. Keep the neighboring frames."""
    with ZipFile(ROOT/"demo.zip") as src:
        meta = json.loads(src.read("frames.json"))
        rows = meta["wrist"]
        ref = next(r for r in rows if eye.ms(r["stamp"],meta["active"]) == -358.5395)
        if mode == "missing":
            rows.remove(ref)
        elif mode == "offset":
            ref["stamp"] += .000001
        elif mode == "absent":
            rows.clear()
        elif mode == "activation":
            meta["active"] += .000001
        elif mode == "order":
            ref["stamp"] = rows[-1]["stamp"]
        elif mode != "extra":
            raise ValueError("unknown synthetic test")
        data = BytesIO()
        with ZipFile(data, "w") as target:
            for camera in ("table","wrist"):
                for n, item in enumerate(meta[camera]):
                    payload = src.read(item["key"])
                    item["key"] = f"{camera}/{n:03}.jpg"
                    target.writestr(item["key"], payload)
            target.writestr("frames.json", json.dumps(meta))
            if mode == "extra":
                target.writestr("../example.jpg", b"bad")
    return data.getvalue()


def compact(outcome):
    event = next((e for e in outcome["events"] if e["kind"]=="reversal"), None)
    return dict(first_turn=event, reason=outcome["reversal"],
                **{k:outcome[k] for k in ("waiting", "issues", "timing_ms")})


def compare():
    report = {}
    for mode in ("missing", "offset", "absent"):
        with ZipFile(BytesIO(alter(mode))) as z:
            item = compact(eye.review(load(), z, pixels=True))
        event = item["first_turn"]
        assert event["read"] == 20 and event["image"]["result"] == "unavailable"
        report[mode] = item
    for key in ("table_transforms", "wrist"):
        record = load()
        if key == "table_transforms":
            record.pop(key)
        else:
            for marks in record["marks"]:
                marks[2] = None
            record["onset"]["wrist"] = [None]*len(record["samples"])
        with ZipFile(ROOT/"demo.zip") as z:
            item = compact(eye.review(record, z, pixels=True))
        if key == "wrist":
            assert item["first_turn"] is None
        else:
            assert item["first_turn"]["image"]["result"] == "unavailable"
        report["without_"+key] = item
    with ZipFile(PRIOR) as app:
        with ZipFile(BytesIO(app.read("demo.zip"))) as z:
            older = eye.review(json.loads(app.read("demo.json")), z, pixels=True)
            assert older["events"][0]["image"]["result"] == "unavailable"
            report["older_pair"] = dict(events=older["events"], clip=older["clip"])
    report["older_logs"] = [compact(eye.review(eye.reader.load(p))) for p in EXAMPLES]
    return report


def main():
    if not __debug__:
        raise ValueError("Use assertions")
    start = process_time()
    result = compare()
    record = sys.argv[1:] == ["--record"]
    save("gaps.json", (json.dumps(result, sort_keys=True, indent=2)+"\n").encode(), record)
    save("gaps.sha256", pins([PRIOR, *EXAMPLES, Path(__file__), ROOT/"build.sha256"]), record)
    print("CPU", round(process_time()-start, 3))


if __name__ == "__main__":
    main()
