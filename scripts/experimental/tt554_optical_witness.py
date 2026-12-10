"""Replay the first strict repair and regression caused by optical arbitration."""
from argparse import ArgumentParser
from unittest.mock import patch

from . import tt462_streak_witness as native
from . import tt554_optical_arbitration as pupil
from .tt4_transfer_trial import _hash, _read, _write


def run(extension=False):
    game = pupil.game
    grades = _read(pupil.ROOT/("results-24.json" if extension else "results.json"))
    chosen = {}
    for panel, result in grades.items():
        for i, (points, _) in enumerate(result["paired"]):
            for point in points:
                for receipt in point["identical_flight_receipts"]:
                    old, new = receipt["pay"]
                    if old == new or not receipt["same_flight_and_signed_prestrike"]:
                        continue
                    key = "rescued" if new else "lost"
                    chosen.setdefault(key, (panel, i, point["point"], receipt["receipt"]))
    ready = _read(game.C.NEAR.source.PLAN)["ready"]
    output = {}
    with (game.C.speed.fast_court(), native.court(ready) as (arena, cad),
          game.C.NEAR.local.partner.enabled([]), patch.object(game.M.C.core,"draw",game.C.plan.DRAW)):
        for kind, (panel, i, point_id, receive) in chosen.items():
            source = game.dest(i,"stock") if panel=="tt537" else pupil.past.stock(i)
            pair = {}
            for role, path in (("stock",source), ("learned",pupil.ROOT/f"{panel}-{i:02d}.json.gz")):
                tape = _read(path)
                count = 0
                proof = []
                for point in tape["points"]:
                    checked = native.replay_point(arena,cad,point,role)
                    if not checked["clearance"]["clear"]:
                        raise ValueError("Arm penetrated signed-replay geometry")
                    count = native.validate_record(checked,point,count)["closing"]
                    proof.append(checked)
                if count != tape["returns"]:
                    raise ValueError("Official counted returns differ")
                pair[role] = dict(source=str(path),sha256=_hash(path),returns=count,points=proof)
            output[kind] = dict(panel=panel,index=i,point=point_id,receive=receive,roles=pair)
    _write(pupil.ROOT/("signed-comparison-24.json" if extension else "signed-comparison.json"), output)
    print({k:(v["panel"],v["index"],v["receive"]) for k,v in output.items()})


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--extension", action="store_true")
    run(parser.parse_args().extension)
