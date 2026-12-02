"""Apply only the optically learned time correction to the same known TT337 points."""
from unittest.mock import patch

from . import tt337_synergy_candidates as direct
from . import tt342_between_frames as optic
from .tt4_transfer_trial import _hash, _read, _write

ROOT=optic.ROOT / "physical"


def run():
    ROOT.mkdir(exist_ok=True,parents=True)
    model=_read(optic.MODEL)
    cases=direct.seal()["cases"]
    basis=direct.build_basis()
    source=direct.examine
    pins=(optic.MODEL,optic.ROOT/"results.json",direct.PLAN,direct.BASIS,
          direct.RESULT,optic.SPLIT)
    plan=dict(inputs={str(f):_hash(f) for f in pins},
              cases=[c["id"] for c in cases],
              scope="Same known two misses and paid protection. Identical public joint basis, time, "
                    "candidate set, clocks, acceptance and real referee. Only a stale fit whose original "
                    "free extrapolation has crossed the empirically observed near-side bounce region is "
                    "synchronized to the current clock. All three assigned games are retained.")
    target=ROOT/"protocol.json"
    if target.exists() and _read(target)!=plan:
        raise ValueError("Camera comparison changed")
    _write(target,plan)

    for case in cases:
        shot=case["id"]
        logs=[]
        tape=ROOT/f"{shot}.json.gz"
        pending=ROOT/f"{shot}-pending-clocks.json"
        def corrected(fork,player,goals,packets,tick):
            current=[]
            for f,spin in packets:
                synced=optic.synchronize(f,tick*optic.DT,model)
                logs.append(dict(tick=tick,source_s=f.time,applied=synced is not f,
                                 original=f.advance(tick*optic.DT)[0].tolist(),
                                 corrected=synced.advance(tick*optic.DT)[0].tolist()))
                current.append((synced,spin))
            _write(pending,logs)
            return source(fork,player,goals,current,tick)
        receipt=ROOT/f"{shot}-camera.json"
        if not receipt.exists():
            if not tape.exists():
                _write(pending,[])
                with (patch.object(direct,"ROOT",ROOT),patch.object(direct,"examine",corrected),
                      patch.object(direct,"build_basis",lambda:basis)):
                    direct.run(case)
            if not pending.exists():
                raise ValueError("Missing optical clock evidence for the completed tape")
            _write(receipt,dict(shot=shot,cameras=_read(pending),source_sha256=_hash(tape)))
        pending.unlink(missing_ok=True)
        if _read(receipt)["source_sha256"]!=_hash(ROOT/f"{shot}.json.gz"):
            raise ValueError("Lost replay provenance")
    with patch.object(direct,"ROOT",ROOT),patch.object(direct,"RESULT",ROOT/"results.json"):
        direct.result()


if __name__=="__main__":
    run()
