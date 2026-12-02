"""Commission independently recorded opposite-end launches under the unchanged TT273 opponent."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np

from . import tt273_cell_commission as native
from . import tt297_frozen_reproduction as reference
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt29_rally_physics import measured_launches
from .tt31_ready import centered
from .tt31_curriculum import card
from .tt286_expanded_flight_audit import replay

ROOT = Path("artifacts/tt301_rotated_releases")
PLAN = ROOT / "protocol.json"
AXES = tuple(prefix + axis for prefix in ("pos_", "vel_", "w_vel_") for axis in "xyz")
SEED = 301021226


def rotate(row):
    # Proper yaw by pi about the vertical through table centre. Angular velocity
    # transforms by the same rotation as linear velocity (determinant +1).
    return dict(id=row["id"], **{k: row[k] if k.endswith("z") else -row[k] for k in AXES})


def vector(row):
    return tuple(row[k] for k in AXES)


def eligible(recordings, assigned, bounds):
    """Keep new source measurements and unique transformed physical states."""
    raw = {vector(r) for r in recordings.values()}
    assigned_raw = {vector(recordings[i]) for i in assigned if i in recordings}
    seen, ids = set(), []
    for i, row in sorted(recordings.items()):
        if i in assigned or vector(row) in assigned_raw:
            continue
        transformed = rotate(row)
        pose = np.array(vector(transformed)[:6])
        if not np.all((bounds[0] < pose) & (pose < bounds[1])):
            continue
        value = vector(transformed)
        if value in raw or value in seen:
            continue
        ids.append(i)
        seen.add(value)
    return ids


def seal():
    past = reference.checked()
    recordings = measured_launches(reference.FEEDS)
    _, _, old_seeds, assigned, bounds, _ = reference.candidate_pool()
    assigned.update(c["id"] for c in past["assessment"])
    old_seeds.update(c[k] for c in past["assessment"] for k in ("seed", "reply_seed"))
    ids = eligible(recordings, assigned, bounds)
    rng = np.random.default_rng(SEED)

    def unused_seed():
        while (s := int(rng.integers(1, 2**30))) in old_seeds:
            continue
        old_seeds.add(s)
        return s

    chosen = rng.choice(ids, 16, replace=False)
    cards = [dict(card(int(i), "full", j, unused_seed()), opening="random", profile="reach",
                  reply_seed=unused_seed()) for j, i in enumerate(chosen)]
    ref = np.asarray([vector(r) for r in recordings.values()])
    ref = ref[np.all((bounds[0] < ref[:, :6]) & (ref[:, :6] < bounds[1]), axis=1)]
    transformed_states = np.asarray([vector(rotate(recordings[i])) for i in ids])
    p = dict(source=str(reference.FEEDS), source_sha256=_hash(reference.FEEDS),
             TT297_sha256=_hash(reference.PLAN), seed=SEED, bounds=bounds.tolist(),
             possible=len(ids), eligible_ids_sha256=digest_json(ids), axes=AXES,
             historical_position_velocity_spin_median=np.median(ref, axis=0).tolist(),
             new_position_velocity_spin_median=np.median(transformed_states, axis=0).tolist(),
             ready=_read(native.PLAN)["ready"], cards=cards,
             raw={str(i): recordings[i] for i in chosen}, shots={str(i): rotate(recordings[i]) for i in chosen},
             method="Uniform among unique previously unassigned opposite-end original measurements within the "
                    "original six physical limits after a rigid rotation. No flight or opponent-outcome filter. "
                    "Separate recording population. Sixteen unfiltered full stationary points, all misses retained.")
    ROOT.mkdir(parents=True, exist_ok=True)
    if PLAN.exists() and digest_json(_read(PLAN)) != digest_json(p):
        raise ValueError("Previously assigned measured shots changed")
    if not PLAN.exists():
        _write(PLAN, p)
    return p


def run():
    p = seal()
    saved = ROOT / "stationary.json.gz"
    rows = _read(saved)["rows"] if saved.exists() else []
    if [r["card"] for r in rows] != p["cards"][:len(rows)]:
        raise ValueError("Saved native games do not match the assigned launches")
    with centered(p["ready"]), closing(native.op.arena()) as arena:
        for c in p["cards"][len(rows):]:
            rows.append(native.play(arena, c, p["shots"][str(c["id"])]))
            _write(saved, dict(plan_sha256=_hash(PLAN), rows=rows))
    with centered(p["ready"]), closing(native.op.arena()) as arena:
        proofs = [replay(arena, r["card"], r) for r in rows]
    counts = Counter(q["proof"] if q["delivery"] else q["outcome"] for g in proofs for q in g["requests"])
    openings = Counter("delivered" if g["requests"][0]["delivery"] else g["requests"][0]["outcome"]
                       for g in proofs)
    _write(ROOT/"audit.json", dict(source_sha256=_hash(saved), counts=counts,
                                   openings=openings, games=proofs))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("seal", "run"))
    args = parser.parse_args()
    if args.command == "seal":
        print(seal()["possible"])
    else:
        run()
