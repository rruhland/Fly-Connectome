"""Exercise existing exact rendering and far-drive backends on the qualified TT478 court."""
import argparse
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch

from . import tt54_training_speedups as packed
from . import tt316_native_driver as drive
from . import tt503_factored_servo as policy
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json

ROOT = Path("artifacts/tt510_court_runtime")
CASES = (("residual", 10151), ("phased", 14531))
BASE = policy.base


@contextmanager
def fast_court():
    """Enter before constructing the worker's single world, and keep active during play."""
    with packed.enabled(), drive.enabled() as motor:
        yield motor


def measure(role, case_id, mode, drive_kernel):
    if role == "residual":
        plan = BASE.seal()
        card = next(card for card in plan["held"] if card["id"] == case_id)
        shot = plan["shots"][str(case_id)]
        archive = BASE.ROOT / f"held-{case_id}-residual.json.gz"
        expected = _read(archive)
        fields = {"actions": "commands", "events": "events", "placements": "placements"}
    else:
        plan = policy.seal()
        i = next(i for i, card in enumerate(plan["assessment"]) if card["id"] == case_id)
        card, shot = policy.incumbent.match.serve(plan, i, 0)
        archive = policy.ROOT / f"streak-{i:02d}-phased.json.gz"
        expected = _read(archive)["points"][0]
        fields = {k: k for k in ("actions", "events", "placements")}
    _, (camera, *_) = BASE.source.motor.WORLD[0]
    capture = camera.capture
    pixels = sha256()
    frames = 0
    hash_cost = 0.

    def read_cameras():
        nonlocal frames, hash_cost
        pair = capture()
        t = process_time()
        for eye in ("left", "right"):
            pixels.update(pair[eye].tobytes())
        hash_cost += process_time() - t
        frames += 1
        return pair

    player = BASE.Player if role == "residual" else policy.Player
    with patch.object(camera, "capture", read_cameras), patch.object(BASE.source, "far", BASE.local.partner), \
            patch.object(BASE.local.court.actor, "Player", player):
        calls = drive_kernel.fast_calls if drive_kernel is not None else 0
        start = process_time()
        wall = perf_counter()
        record = BASE.local.court.native(card, shot, role)["record"]
        wall = perf_counter() - wall
        cpu = process_time() - start
    digests = {k: digest_json(record[k]) for k in fields}
    if any(digests[k] != digest_json(expected[v]) for k, v in fields.items()):
        raise ValueError(f"Changed archived {role} tape on {case_id}")
    if mode == "fast" and (not camera.hardware or drive_kernel.fast_calls <= calls):
        raise ValueError("Requested acceleration missing on this host")
    return dict(role=role, case=case_id, archive=str(archive), archive_sha256=_hash(archive),
                events=digests["events"], actions=digests["actions"], placements=digests["placements"],
                public=digest_json(record["public_demonstration"]), rgb=pixels.hexdigest(),
                frames=frames, commands=len(record["actions"]), cpu=cpu, wall=wall,
                rgb_hash_cpu=hash_cost, fast_drive_calls=drive_kernel.fast_calls-calls if drive_kernel else 0)


def run(mode, repeat, core):
    ROOT.mkdir(exist_ok=True)
    cases = list(CASES)
    if repeat % 2:
        cases.reverse()
    with ExitStack() as stack:
        backend = stack.enter_context(fast_court()) if mode == "fast" else None
        BASE.source.motor.worker([core])
        rows = [measure(role, case, mode, backend) for role, case in cases]
    _write(ROOT / f"{mode}-{repeat}.json", rows)


def summarize():
    rows = {(mode, n): _read(ROOT / f"{mode}-{n}.json")
            for mode in ("stock", "fast") for n in (0, 1)}
    comparisons = []
    for role, case_id in CASES:
        times = {}
        hashes = set()
        for mode in ("stock", "fast"):
            runs = [next(r for r in rows[mode, n] if (r["role"], r["case"]) == (role, case_id))
                    for n in (0, 1)]
            for r in runs:
                hashes.add(tuple(r[k] for k in ("rgb", "public", "actions", "events", "placements",
                                                "archive_sha256", "commands", "frames")))
            times[mode] = dict(cpu=sum(r["cpu"] - r["rgb_hash_cpu"] for r in runs) / len(runs),
                               wall=sum(r["wall"] for r in runs) / len(runs))
        if len(hashes) != 1:
            raise ValueError(f"Cross-backend public or native mismatch on {case_id}")
        comparisons.append(dict(case=case_id, role=role, commands=runs[0]["commands"],
                                rgb_pairs=runs[0]["frames"], mean_seconds=times))
    pooled = {unit: 1 - sum(c["mean_seconds"]["fast"][unit] for c in comparisons)
                         / sum(c["mean_seconds"]["stock"][unit] for c in comparisons)
              for unit in ("wall", "cpu")}
    _write(ROOT / "comparison.json", dict(cases=comparisons, pooled_saved_fraction=pooled,
           scope="Two known full engineering points, four runs per case. CPU excludes full RGB verification "
                 "hash cost. Wall includes hashing and concurrent research workloads."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("stock", "fast", "summarize"))
    parser.add_argument("repeat", type=int, nargs="?", default=0)
    parser.add_argument("--core", type=int, default=1)
    args = parser.parse_args()
    if args.mode == "summarize":
        summarize()
    else:
        run(args.mode, args.repeat, args.core)
