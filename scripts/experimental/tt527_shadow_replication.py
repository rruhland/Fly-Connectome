"""Replicate the unchanged TT521 shadow-reference arm on 24 fresh complete streaks."""
import argparse
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np

from . import tt521_full_streaks as prior
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json

ROOT = Path("artifacts/tt527_shadow_replication")
PLAN = ROOT / "protocol.json"
SEED = 527121024
ROLES = ("stock", "shadow")


def register():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        return check()
    comparison = _read(prior.ROOT / "results.json")
    if not comparison["complete"] or comparison["roles"]["shadow"]["median"] <= comparison["roles"]["stock"]["median"]:
        raise ValueError("Original complete-game comparison did not improve the median")
    pool, raw = prior.MATCH.measured()
    _, _, seeds, deny, limits, _ = pool.reference.candidate_pool()
    history = prior.T.C.NEAR.source.G
    files = set(history.manifests(before=527))
    for directory in ROOT.parent.glob("tt[45][0-9][0-9]_*"):
        if directory == ROOT:
            continue
        for pattern in ("**/protocol.json", "*starts.json", "*plan.json", "*allocation*.json",
                        "**/streak-*.json.gz", "**/stream-*.json.gz", "**/new-*-original.json.gz"):
            files.update(directory.glob(pattern))
    for file in sorted(files):
        obj = _read(file)
        for record in history.fresh.records(obj):
            ident = record.get("id", record.get("release"))
            if isinstance(ident, int):
                deny.add(ident)
            seeds.update(record[k] for k in ("seed", "reply_seed") if isinstance(record.get(k), int))
        if isinstance(obj, dict):
            decks = obj.get("decks", {})
            for deck in [obj, *(decks.values() if isinstance(decks, dict) else ())]:
                if isinstance(deck, dict):
                    reserves = deck.get("continuation_ids", [])
                    # Older manifests list the full draw population; actual draws appear in tapes.
                    if len(reserves) <= 256:
                        deny.update(i for i in reserves if isinstance(i, int))


    def fingerprint(i):
        return digest_json({k: v for k, v in pool.rotate(raw[i]).items() if k != "id"})

    rng = np.random.default_rng(SEED)
    seen = {fingerprint(i) for i in deny if i in raw}
    ids = []
    for ident in rng.permutation(sorted(pool.eligible(raw, deny, limits))):
        i = int(ident)
        key = fingerprint(i)
        if key not in seen:
            ids.append(i)
            seen.add(key)
        if len(ids) == 56:
            break
    if len(ids) != 56:
        raise ValueError(f"Too few disjoint measured starts: {len(ids)}, {len(deny)} exclusions, {len(seen)} seen")

    def draw_seed():
        while (value := int(rng.integers(1, 2**30))) in seeds:
            pass
        seeds.add(value)
        return value

    cards = [dict(pool.card(i, "full", j, draw_seed()), index=j, opening="random", profile="reach",
                  exposure=("compact", "lateral")[j % 2], reply_seed=draw_seed()) for j, i in enumerate(ids[:24])]
    paths = (Path(__file__), Path(prior.__file__), Path(prior.live.__file__), prior.PLAN,
             prior.ROOT / "results.json", prior.ROOT / "disabled-parity.json.gz")
    plan = dict(seed=SEED, assessment=cards, shots={str(i): pool.rotate(raw[i]) for i in ids[:24]},
                continuation_ids=ids[24:], pins={str(f): _hash(f) for f in paths}, roles=ROLES,
                decision="Replicate the unchanged full16 median gain, examining total, immediate faults, longest "
                         "and both widths. No refitting, new action selection, or early stop. Count only the "
                         "ordinary win-carry full streak up to the first playable arm fault. Full goal requires "
                         "median 30 and a verified 100; a positive replication below goal is partial progress.")
    _write(PLAN, plan)
    return plan


def check():
    p = _read(PLAN)
    if any(_hash(Path(f)) != v for f, v in p["pins"].items()):
        raise ValueError("Registered source or provenance changed")
    return p


def play(part):
    p = check()
    prior.T.C.worker((part,))
    with patch.object(prior, "ROOT", ROOT), patch.object(prior, "PLAN", PLAN):
        for i in range(part, 24, 4):
            for role in (ROLES if i % 2 else ROLES[::-1]):
                prior.play_stream(p, i, role)


def report():
    p = check()
    roles = {}
    rows = []
    for i, c in enumerate(p["assessment"]):
        row = dict(index=i, id=c["id"], width=c["exposure"])
        for role in ROLES:
            tape = _read(ROOT / f"streak-{i:02d}-{role}.json.gz")
            prior.MATCH.verify_stream(tape, p, i)
            if not tape["complete"] or tape["plan_sha256"] != _hash(PLAN):
                raise ValueError("Incomplete or mismatched streak")
            row[role] = tape["returns"]
        rows.append(row)
    for role in ROLES:
        xs = [r[role] for r in rows]
        roles[role] = dict(total=sum(xs), median=median(xs), zeros=xs.count(0), best=max(xs),
                           width_medians={w: median(r[role] for r in rows if r["width"] == w) for w in ("compact", "lateral")})
    _write(ROOT / "results.json", dict(roles=roles, rows=rows, protocol=_hash(PLAN)))
    print(roles)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "play", "report"))
    parser.add_argument("--part", type=int, choices=range(4))
    args = parser.parse_args()
    if args.action == "register":
        register()
    elif args.action == "play":
        play(args.part)
    else:
        report()
