"""Count what actually ended long and short ordinary SO-101 rallies across the audited corpus."""

from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import tt165_rally_age as age
from .tt4_transfer_trial import _hash, _read, _write

SOURCE = Path("artifacts/tt150_paid_center/corpus-expanded.protocol.json")
CUTS = (0, 1, 5, 15, 30, 50, 100)


def main():
    design = _read(SOURCE)
    groups = {j: Counter() for j in CUTS}
    seen = set()
    repeats = 0
    source_games = {}
    all_count = 0
    for src in design["sources"]:
        p = Path(src["source"])
        if _hash(p) != src["sha256"]:
            raise ValueError("Court data differ from the independent inventory")
        d = _read(p)
        source_games[str(p)] = 0
        for c, r in zip(d["cards"], d["rows"], strict=True):
            all_count += 1
            # Deduplicate the same physical point and commands across saved courses.
            key = (
                c["id"],
                c["seed"],
                c["reply_seed"],
                sha256(np.asarray(r["actions"], dtype="<f8").tobytes()).hexdigest(),
            )
            if key in seen:
                repeats += 1
                continue
            seen.add(key)
            source_games[str(p)] += 1
            score = r["score"]["learner"]
            bucket = groups[max(j for j in CUTS if score >= j)]
            bucket["games"] += 1
            delivered = list(age.offers(r))
            for i, kind, paid in delivered:
                stage = groups[max(j for j in CUTS if i >= j)]
                stage[kind + "_offered"] += 1
                stage[kind + "_paid"] += paid
            if delivered and not delivered[-1][-1]:
                bucket[delivered[-1][1] + "_terminal_miss"] += 1
            else:
                bucket["no_terminal_receiving_miss"] += 1
    _write(
        age.ROOT / "terminal-offers.json",
        dict(
            source=_hash(SOURCE),
            total=all_count,
            distinct=len(seen),
            duplicate_rows=repeats,
            groups=groups,
            sources=source_games,
            definition="Cumulative paid depth immediately before a measured terminal miss; opponent failures/points without an unpaid near-side offer are separate. Bounds of low (<1m) and center (<0.10m absolute x) refer to the same projected receiving plane. Archive is a collection of ordinary policies with shared draw streams; distinct recorded games are not independent statistical replicates.",
        ),
    )


if __name__ == "__main__":
    main()
