"""Replay the actual changed low opening's complete live and control points."""
from pathlib import Path
from unittest.mock import patch

from . import tt286_expanded_flight_audit as viewer, tt311_low_practice_opponent as drill
from .tt4_transfer_trial import _read, _write

BASE=Path("artifacts/tt314_low_course")
OUT=BASE/"replay"
SHOT=11429


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    metrics={}
    with patch.object(drill.native.op,"portfolio",drill.menu):
        for role,title in (("frozen","Before practice"),("live","Online practice")):
            source=BASE/(role+".json.gz")
            viewer.movie(source,OUT/role,f"Same low opening  |  {title}",shot=SHOT)
            doc=_read(source)
            row=next(r for r in doc["rows"] if r["shot"]["id"]==SHOT)
            offer=row["placements"]["delivered"][0]
            hit=offer["near_contact"]
            exit_event=next(e for e in row["events"] if e["kind"]=="separation" and
                     e.get("collider")=="learner_racket" and e["time"]>=hit["time"])
            reply=row["placements"]["delivered"][1] if len(row["placements"]["delivered"])>1 else None
            physics=_read(OUT/(role+".json"))
            metrics[role]=dict(actual_incoming=viewer.digest_json([offer["far_contact"],offer["near_bounce"]]),
                               legal_arm=row["score"]["learner"],legal_far=row["score"]["opponent"],
                               first_landed=offer["near_landed"],contact=hit,exit=exit_event,
                               first_reply=reply["near_bounce"] if reply else None,
                               stock_cad=physics["clearance"])
    if (metrics["frozen"]["actual_incoming"]!=metrics["live"]["actual_incoming"] or
        metrics["frozen"]["first_landed"] or not metrics["live"]["first_landed"] or
        not metrics["live"]["first_reply"]):
        raise ValueError("Missing exact control, changed opening or physical answer")
    _write(OUT/"comparison.json",metrics)


if __name__=="__main__":
    run()
