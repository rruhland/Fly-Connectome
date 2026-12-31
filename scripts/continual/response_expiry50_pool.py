"""CL2050. Descriptive sensitivity across earlier paired cohorts, separate from locked calls."""
import argparse
import json
import numpy as np
from . import response_expiry50_report as current
from . import response_smooth43_report as smoother
from . import response_rate39_report as first


def pair(rows, refs):
    def grade(items):
        result = smoother.earlier.base.grade(items, True)
        return {k: result[k] for k in ("n", "active", "late", "combined", "combined50", "coast", "measured")}
    difference = {}
    for key, count in (("combined", 1), ("combined", 2), ("combined", 3),
                       ("combined", 4), ("combined50", 2)):
        x, y = (np.array([r[key] >= count for r in group]).astype(int) for group in (rows, refs))
        room = (x-y).reshape(-1, 8, 24).sum(axis=1)
        cohort = room.sum(axis=1)
        difference[f"{key}_{count}"] = dict(gained=int((x > y).sum()), lost=int((x < y).sum()),
            rooms=int(room.size), room_wins=int((room > 0).sum()), room_losses=int((room < 0).sum()),
            cohort=cohort.tolist(), omitting_best_room=int(room.sum()-max(0, room.max())),
            omitting_best_cohort=int(room.sum()-max(0, cohort.max())))
    return dict(actor=grade(rows), reference=grade(refs), effects=difference)


def pooled(body):
    cohorts = [source.read(body)[0] for source in (first, smoother, current)]
    def collect(name):
        return [row for d in cohorts for row in d[name]]
    motor = collect("unconditional")
    control = collect("unconditional_frozen")
    stock = collect("stock")
    smooth = cohorts[1]["full"]+cohorts[2]["independent"]
    for i, row in enumerate(motor):
        assert (row["j"], row["i"]) == divmod(i % 192, 24)
        assert row["start"] == stock[i]["start"] == control[i]["start"]
        if i >= 192:
            assert row["start"] == smooth[i-192]["start"]
    return dict(unconditional_vs_stock=pair(motor, stock), online_vs_frozen=pair(motor, control),
                immediate_vs_unconditional=pair(smooth, motor[192:]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    data = {body: pooled(body) for body in ("test", "desk")}
    for body, panel in data.items():
        for label, result in panel.items():
            print(body, label, result["actor"]["combined"], result["reference"]["combined"],
                  result["effects"]["combined_2"])
    payload = json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    path = current.ROOT/"pooled.json"
    if args.record and not path.exists():
        with path.open("xb") as f:
            f.write(payload)
    assert payload == path.read_bytes()


if __name__ == "__main__":
    main()
