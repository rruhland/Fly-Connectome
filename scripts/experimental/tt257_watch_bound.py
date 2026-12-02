"""Replay any recorded reachable-opponent point from its actual motor commands."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import tt31_replay, tt256_reachable_opponent as opponent
from .tt31_ready import centered
from .tt4_transfer_trial import _hash, _read, _write


def watch(source, index, movie):
    doc = _read(source)
    row = doc["rows"][index]
    if row["reach_version"]["atlas"] != _hash(opponent.ATLAS):
        raise ValueError("Wrong physical opponent atlas")
    if row["reach_version"]["implementation"] != _hash(Path(opponent.__file__)):
        raise ValueError("Changed opponent implementation")
    frame = tt31_replay.draw_frame

    def arena(d, j, **kw):
        return opponent.arena([d["cards"][j]], **kw)

    def labeled(a, renderer, observer, title, both):
        return frame(a, renderer, observer, "Reachable shots  |  SO-101 arm returns", a.legal_returns)

    output = movie.with_suffix(".json")
    doc["opening_side"] = 1
    with TemporaryDirectory(dir=movie.parent) as scratch:
        rendered = Path(scratch) / movie.name
        audit = rendered.with_suffix(".json")
        with (centered(doc["ready"]), patch.object(tt31_replay, "make_arena", arena),
              patch.object(tt31_replay, "draw_frame", labeled)):
            tt31_replay.replay_game(doc, source, row["shot"]["id"], audit, rendered, cad=True,
                                    seed=row["opponent_seed"])
        receipt = _read(audit)
        rendered.replace(movie)
    receipt.update(arm_returns=row["score"]["learner"], far_returns=row["score"]["opponent"],
                   tape_sha256=_hash(source), game_index=index)
    _write(output, receipt)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("index", type=int)
    p.add_argument("movie", type=Path)
    args = p.parse_args()
    watch(args.source, args.index, args.movie)
