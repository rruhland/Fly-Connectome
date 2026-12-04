"""Reissue the previously rewarded archive under both TT497 readouts on the original court."""
from pathlib import Path

from . import tt497_earned_rehearsal as study
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write


def main():
    from .tt483_score import tally
    p = study.seal()
    root = study.ROOT/"practiced"
    root.mkdir(exist_ok=True)
    manifest = root/"plan.json"
    pins = {str(f):_hash(f) for f in (Path(__file__),study.PLAN,study.MODEL)}
    register = dict(pins=pins,sources=p["anchors"],method="Use all previously observed TT488 initial ordinary points. "
                    "The rehearsal role saw inward public observations leading to the incumbent's 47 legal returns. "
                    "Both challenger roles play every entire point, including original misses. The frozen incumbent "
                    "tapes are reused after exact reissue of the first complete source. Count prior earned openings and "
                    "complete point lengths. These sources are previous practice, and are not fresh transfer.")
    if manifest.exists() and register != _read(manifest):
        raise ValueError("Changed registered retention panel")
    _write(manifest,register)
    study.base.source.motor.worker([0])
    study.reference()
    cards = []
    for i,filename in enumerate(p["anchors"]):
        original = _read(Path(filename))
        c = original["card"]
        cards.append(c)
        if i == 0:
            rec = study.run(c,original["shot"],"residual")["record"]
            for k in ("actions","events","placements"):
                if digest_json(rec[k])!=digest_json(original[k]):
                    raise ValueError(f"Historical base receipt mismatch: {k}")
        for name in p["roles"]:
            dest = root/f"practiced-{c['id']}-{name}.json.gz"
            if dest.exists():
                continue
            if name == "residual":
                record = original
                summary = original["summary"]
            else:
                result = study.run(c,original["shot"],name)
                record,summary=result["record"],result["summary"]
            _write(dest,dict(card=c,role=name,source=filename,plan=_hash(manifest),summary=summary,
                             events=record["events"],placements=record["placements"],commands=record["actions"]))
    if len({c["id"] for c in cards}) != len(cards):
        raise ValueError("Repeated source point")
    study.reference()
    _write(root/"retention.json",tally(root,cards,p["roles"],"practiced"))


if __name__=="__main__":
    main()
