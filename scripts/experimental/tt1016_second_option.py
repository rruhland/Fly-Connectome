"""Try a different witnessed TT261 sector before TT817's ordinary fallback."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import tt957_mixed_practice as stock
from .tt4_transfer_trial import _hash, _read, _write

G, Y = stock.G, stock.Y
P = G.P
ROOT = Path("artifacts/tt1016_second_option")
PLAN = ROOT / "protocol.json"
SEED = 1016121226
INDICES = list(range(stock.N))
SECTORS = ("left", "right", "forward_low", "high")
ORIGINAL = P.portfolio


def portfolio(card, leg, fallback=True):
    rows = ORIGINAL(card, leg, fallback)
    requested = P.family(card, leg)
    if requested == "ordinary":
        return rows
    pool = [s for s in SECTORS if s != requested]
    rng = np.random.default_rng([card["reply_seed"], leg, SEED])
    sector = pool[int(rng.integers(len(pool)))]
    second = dict(sector=sector, target=P.OP.old.sector_sample(sector, rng))
    rows.insert(len(rows) - int(fallback), second)
    return [dict(q, rank=i) for i, q in enumerate(rows)]


@contextmanager
def course(arena):
    # Y.course restores TT817's mixed family scheduler and the original TT934 player.
    with Y.course(arena), patch.object(P.OP, "portfolio", portfolio):
        yield


def validate(game):
    G.check_families(game)
    for pt in game["points"]:
        for req in pt["placements"]["requested"]:
            if "portfolio" not in req:
                continue
            rows = portfolio(pt["card"], req["leg"])
            original = ORIGINAL(pt["card"], req["leg"])
            if (rows != req["portfolio"] or rows[:-2] != original[:-1]
                    or rows[-1]["target"] != original[-1]["target"] or rows[-1]["sector"] != "core"):
                raise ValueError("Altered first option, incumbent fallback, or planned independent draw")
            i = req["selected_index"]
            if i is not None and (req["selected_sector"] != rows[i]["sector"]
                                  or req["selected_target"] != rows[i]["target"]):
                raise ValueError("Commitment does not match the drawn option")


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError("Assignment already sealed")
    old = _read(stock.PLAN)
    files = [Path(m.__file__) for m in (stock, G, Y, P, P.OP, P.OP.old, P.OP.stock, P.mixed.high)]
    files += [Path(__file__), stock.PLAN, stock.ROOT / "early.json"]
    files += [stock.ROOT / f"early-{i:02}.json.gz" for i in INDICES]
    pins = old["pins"]
    pins.update({str(f.resolve().relative_to(Path.cwd())): _hash(f) for f in files})
    if not all(_hash(Path(f)) == sha for f, sha in pins.items()):
        raise ValueError("Historical assignment changed")
    _write(PLAN, dict(deck=old["deck"], start=old["start"], indices=INDICES, roles=["early"],
        pins=pins, additional_seed=SEED, sectors=SECTORS,
        method="Historical TT957 starts, order, warm state and online public controller. "
               "Repeat every complete streak through arm loss, including any continuation after a far miss. "
               "Keep all original openings, ordinary legs, TT817 expansions and its last ordinary fallback. "
               "Before that fallback on expanded legs only, try a single independently drawn continuous "
               "TT261 target in a different sector, uniformly among the other three. No pooled solver "
               "for the extra high option. Keep the same physical search, reach and commitment gates.",
        gate="Practice supply only. Require at least 99% physical answers, fewer core fallbacks as a "
             "fraction of delivered expansion requests, more actual extreme touches per earned delivery "
             "(|x| > .30, z < 1 or z >= 1.25), and no decline in expected distinct supported touch "
             "cells on an equal size sample of earned deliveries. Report full raw scores, physical "
             "coverage, pre-touch reach and redundancy separately. No qualification on this historical deck."))


def run(core):
    # Leave the intentional first-family validator in place, then validate every alternative too.
    with patch.multiple(G, ROOT=ROOT, PLAN=PLAN, ROLES=("early",), INDICES=INDICES,
                        motor=Y.motor, context=course):
        G.run("early", core)
    for i in INDICES:
        validate(_read(ROOT / f"early-{i:02}.json.gz"))


if __name__ == "__main__":
    if sys.argv[1] == "design":
        design()
    elif sys.argv[1] == "run":
        run(int(sys.argv[2]))
