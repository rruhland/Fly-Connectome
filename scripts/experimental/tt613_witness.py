"""Independently reissue signed controls with no camera, predictions or learning."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import tt462_streak_witness as W, tt613_online_forecast as T
from .tt4_transfer_trial import _read, _write, _hash

A = T.A
S = A.S


def verify(i):
    deck = T.check()["deck"]
    f = T.path("carry",i)
    z = _read(f)
    assert z["protocol"]==_hash(T.PLAN) and z["complete"]
    S.match.verify_stream(z,deck,i)
    start = process_time()
    ready = _read(S.C.NEAR.source.PLAN)["ready"]
    proofs = []
    count = 0
    with (S.C.speed.fast_court(),W.court(ready) as (a,cad),S.C.NEAR.local.partner.enabled([]),
          patch.object(S.M.C.core,"draw",A.DRAW)):
        for p in z["points"]:
            proof = W.replay_point(a,cad,p,"carry")
            count = W.validate_record(proof,p,count)["closing"]
            assert proof["clearance"]["clear"]
            proofs.append(proof)
    assert count==z["returns"]
    result = dict(protocol=_hash(T.PLAN),source=_hash(f),verifier=_hash(Path(__file__)),
                  index=i,assigned=deck["assessment"][i]["id"],returns=count,points=proofs,
                  controls=sum(p["controls"] for p in proofs),cpu=process_time()-start)
    _write(T.ROOT/f"witness-{i:02}.json.gz",result)
    print(i,count,result["controls"],round(result["cpu"],2),flush=True)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("index",type=int)
    verify(ap.parse_args().index)
