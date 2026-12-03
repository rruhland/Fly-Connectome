"""Use attained width to transport an early acquired paddle orientation."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt459_early_crossing as e, tt459_forward_finish as f
from .tt395_optical_board import BodyMap
from .tt4_transfer_trial import _hash, _read, _write

# (additional wrist roll at +0.335 m, additional shoulder at +0.335 m)
# The first is the measured optical face-normal change divided by its local
# roll response. The remaining options account for limited dynamic authority.
OPTIONS = ((.22,0.),(.32,.09),(.29,0.),(.23,.13),(.40,.06),(.17,.09),(.35,-.04),(.47,.13))


def play(card, shot, package, late=None):
    class Transport(f.Finished):
        def command(self, t, x, q, ref, stride, lo, hi, u):
            if self.target is None:
                width = 0.
            else:
                width = float(np.clip((self.target-package["edge"])/.056,0.,1.55))
            hold = self.params
            kick = self.finish
            self.params = list(hold)
            self.params[2] += package["variant"][0]*width
            self.finish = [kick[0]+package["variant"][1]*width,kick[1]]
            try:
                return super().command(t,x,q,ref,stride,lo,hi,u)
            finally:
                self.params = hold
                self.finish = kick

    with patch.object(e,"Crossing",Transport):
        return e.play(card,shot,package["base"],late)


def acquire(deck):
    root = e.ROOT
    original_model = _read(root/"finish-model.json")
    transfer_path = root/"finish-transfer.json.gz"
    naive = _read(transfer_path)
    assert naive["audit"]["grade"]["opening"]==0 and naive["audit"]["touch"] is not None
    assert naive["model"]==_hash(root/"finish-model.json")
    trace = _read(root/"finish-practice.json.gz")["rows"][original_model["index"]]["point"]["early"]
    edge = max(v["target"] for v in trace)+.008
    plan = root/"transport-protocol.json"
    package = dict(base=original_model["params"],edge=edge,coarse_options=OPTIONS,
                   pre_practice_transfer=_hash(transfer_path),original_witness=_hash(root/"finish-practice.json.gz"),
                   controller=_hash(Path(__file__)),limit=len(OPTIONS))
    if not plan.exists():
        _write(plan,package)
    assert e.digest_json(_read(plan))==e.digest_json(package)
    c = e.card(deck,e.HELD)
    s = deck["shots"][str(e.HELD)]
    path = root/"transport-practice.json.gz"
    data = _read(path) if path.exists() else dict(protocol=_hash(plan),rows=[])
    assert data["protocol"]==_hash(plan)
    for i,opt in enumerate(OPTIONS):
        model = dict(base=package["base"],edge=edge,variant=opt)
        if i<len(data["rows"]):
            attempt = data["rows"][i]
        else:
            row = play(c,s,model)
            results = e.compact(row,BodyMap(),naive["before"])
            attempt = dict(model=model,point=row,audit=results)
            data["rows"].append(attempt)
            _write(path,data)
            print("transport",i,opt,results["grade"],(f.departure(row) or {}).get("velocity"),
                  row["events"][-1]["reason"],flush=True)
        if attempt["audit"]["grade"]["opening"]==1:
            model.update(training=[e.TRAIN,e.HELD],evidence=_hash(path),source_row=i)
            before = e.card(deck,e.TRAIN)
            a = play(before,deck["shots"][str(e.TRAIN)],model)
            assert e.prior.compact(a)==original_model["measured"]["compact"]
            _write(root/"transport-model.json",model)
            _write(root/"transport-retention.json.gz",a)
            return


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("--core",type=int,default=2)
    a = parser.parse_args()
    e.motor.worker([a.core])
    acquire(e.prior.seal())
