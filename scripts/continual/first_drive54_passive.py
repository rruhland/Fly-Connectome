"""CL2054. Exploratory comparison with the exact same releases over a stationary blade."""
import argparse
import json
from time import process_time
import numpy as np

from . import first_drive54_live as study, first_drive54_report as report

ROOT = report.ROOT
c = study.dev.c


def stationary():
    rows = []
    for i in range(study.N):
        seed = study.SEED+i
        zeros = np.zeros((study.T, 60, 5))
        p = study.old.launches(seed, study.T, "desk")
        q = study.old.launches(seed, study.T, "test")
        desk = c.Court(p).advance(zeros, dense=True)
        signed = study.old.delivery.sim.Court(q, study.old.profile(seed, "test")).advance(zeros, dense=True)
        np.testing.assert_array_equal(desk, signed)
        rows.append(desk)
    return np.stack(rows).transpose(1, 0, 2, 3, 4).reshape(-1, 60, 22, 26)


def compare(frames, rows):
    measured = []
    for lane, r in zip(frames, rows, strict=True):
        if not r["active"] or not r["clearance"]:
            continue
        samples = lane[:r["end"]]
        first = c.contacts(samples)[0]
        heights = report.prior.grade.common_heights(samples, c)
        assert abs(first[0]) < 1.e-8
        measured.append([first[1], heights[0][1], r["hits"][0][1], r["clearance"][0][1], r["hits"][0][0]])
    x = np.array(measured)*1.e3
    delta = x[:, 2:4]-x[:, :2]
    return dict(n=len(x), means=x.mean(0).tolist(), gained5=(delta >= 5.).sum(0).astype(int).tolist(),
                lost5=(delta <= -5.).sum(0).astype(int).tolist(),
                propelled=int(((delta[:, 0] >= 5.) & (delta[:, 1] >= 5.) & (x[:, 4] > 50.)).sum()))


def evaluate():
    frames = stationary()
    result = {}
    for body in ("test", "desk"):
        hist = report.read(body)["histories"]
        result[body] = {key: {k: compare(frames, rows) for k, rows in block.items()}
                        for key, block in hist.items()}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    start = process_time()
    values = evaluate()
    payload = json.dumps(values, allow_nan=False, separators=(",", ":"), sort_keys=True).encode()
    path = ROOT/"passive.json"
    if args.record and not path.exists():
        with path.open("xb") as output:
            output.write(payload)
    assert path.read_bytes() == payload
    for name in values:
        for role in ("original", "learned"):
            print(name, role, values[name]["earlier"][role])
    print("CPU s", round(process_time()-start, 3))


if __name__ == "__main__":
    main()
