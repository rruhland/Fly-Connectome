"""Prospective native transfer panel. No tuning between starts or opportunity replacement."""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import tt613_online_forecast as T, tt613_report as audit
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

A = T.A
ROOT = Path("artifacts/tt615_fresh_transfer")
PLAN = ROOT/"protocol.json"
ROLES = ("carry","cold","frozen","stock")
SEED = 615121145
PRIOR = T.path("carry",23)
HISTORY = T.ROOT/"summary.json"
BASE = T.Memory


class Memory(BASE):
    def __init__(self,role,state=None):
        if state is None and role=="carry":
            state = _read(PLAN)["start"]
        super().__init__(role,state)


def path(role,i):
    return ROOT/f"{role}-{i:02}.json.gz"


def allocate():
    # Extend the original allocator's exclusions to every intervening protocol.
    alloc = A.roster
    scanner = alloc.S.C.NEAR.source.G
    original = scanner.manifests
    def expanded(before):
        files = set(original(before=615))
        for folder in ROOT.parent.glob("tt[456][0-9][0-9]_*"):
            if folder==ROOT:
                continue
            for pat in ("**/*protocol.json","*plan.json","*deck*.json","*allocation*.json",
                        "*starts.json","**/streak-*.json.gz","*enrollment.json"):
                files.update(folder.glob(pat))
        return sorted(files)
    with (patch.multiple(alloc,ROOT=ROOT,SEED=SEED,NEW={"panel":24}),
          patch.object(scanner,"manifests",expanded)):
        decks,count = alloc.fresh_decks()
    return decks["panel"],count


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    T.check()
    prior = _read(HISTORY)
    assert prior["advance"] and prior["results"]["carry"]["files"][-1]==_hash(PRIOR)
    start = _read(PRIOR)["end"]
    assert start["n"]==170 and start["wins"]==146
    deck,count = allocate()
    reserved = set(deck["continuation_ids"]) | {c["id"] for c in deck["assessment"]}
    assert len(reserved)==len(set(deck["fingerprints"].values()))==40
    files = [Path(__file__),Path(T.__file__),Path(audit.__file__),T.PLAN,T.forecast.PLAN,T.forecast.MODEL,
             Path(A.roster.__file__),Path(A.S.match.__file__),HISTORY,PRIOR,Path(A.S.C.NEAR.local.partner.__file__)]
    p = dict(seed=SEED,deck=deck,roles=ROLES,allocator_files=count,start=start,
        pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        assignment="All 24 new starts in deck order, alternating compact and lateral. Same feeds and reply draws by "
                   "index for each arm. Keep wins, skip serves, count only earned returns, no arm reset of memory, "
                   "no censored replacements. Native TT478. No optimization on this panel.",
        primary="carry alone is the prespecified milestone candidate. Warm from TT613's final state after 170 "
                "observations. Continue updating on public successes and faults including across starts. "
                "Require median >=30 and <=1 immediate fault before confirmation on a larger independently sealed "
                "roster. A 100 also needs independent signed replay and geometry clearance.",
        controls="cold is the same updating learner without the 170 historical outcomes. frozen uses the exact "
                 "same teacher bank without updates. stock is original TT553. Compare total, median, zeros, first 12 "
                 "and last 12. Report all arms and pairs. One panel cannot demonstrate general retention.",
        learning="Require warm carry to beat cold on first-12 total and median to support accelerated acquisition here. "
                 "Look for improved full median and total vs TT553 and frozen. Treat inconclusive gains as exploratory.")
    _write(PLAN,p)
    print(count,len(reserved),[c["id"] for c in deck["assessment"]],flush=True)


def check():
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p["pins"].items())
    T.check()
    return p


def stock():
    p = check()
    A.S.C.worker([ROLES.index("stock")])
    for i in range(24):
        dest = path("stock",i)
        z = _read(dest) if dest.exists() else dict(protocol=_hash(PLAN),points=[],complete=False,returns=0,
                                                    role="stock",index=i)
        assert z["protocol"]==_hash(PLAN)
        A.S.match.verify_stream(z,p["deck"],i)
        while not z["complete"]:
            if z.get("censored"):
                raise ValueError("Native timeout")
            j = len(z["points"])
            card,shot = A.S.match.serve(p["deck"],i,j)
            one = T.game.episode(card,shot,j,z["returns"],T.game.Policy(None))
            z["points"].append(one)
            if one["reason"]=="timeout":
                z["censored"]=True
                _write(dest,z)
                raise ValueError("Native timeout")
            z.update(complete=one["reason"]=="arm_fault",returns=one["closing_count"])
            A.S.match.verify_stream(z,p["deck"],i)
            _write(dest,z)
        print("stock",i,z["returns"],flush=True)


def context():
    return patch.multiple(T,ROOT=ROOT,PLAN=PLAN,Memory=Memory,ROLES=ROLES,
                          old=SimpleNamespace(path=lambda stage,i,role:path("stock",i)))


def run(role):
    check()
    if role=="stock":
        stock()
    else:
        with context():
            T.run(role)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=("design",*ROLES))
    arg = ap.parse_args().mode
    design() if arg=="design" else run(arg)
