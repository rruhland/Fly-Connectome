"""Physical offer map, failed-delivery ledger, and one exact new held conversion."""
from argparse import ArgumentParser
from unittest.mock import patch

from . import tt307_physical_report as proof, tt330_ordinary_tracking as exam
from .tt4_transfer_trial import _hash, _read, _write

ROOT=exam.ROOT/"reach"
SOURCES={"stock":(exam.full.ROOT,"stock"),"conditional":(exam.full.ROOT,"feedback"),
         "tracking":(exam.ROOT,"feedback")}
SHOT=4083


def audit(role):
    folder,key=SOURCES[role]
    exam.full.finished(key,folder=folder)
    src=folder/(key+".json.gz")
    out=ROOT/(role+".json.gz")
    if out.exists() and _read(out)["source_sha256"]==_hash(src):
        return
    with patch.object(proof.audit,"replay",proof.proof_replay):
        proof.audit.audit_file(src,out)


def report():
    poses=proof.calibration.calibration()
    results={}
    for role,(folder,k) in SOURCES.items():
        archive=ROOT/(role+".json.gz")
        src=folder/(k+".json.gz")
        d=_read(archive)
        if d["source_sha256"]!=_hash(src):
            raise ValueError("Old path audit")
        results[role]=proof.summarize(exam.full.finished(k,folder=folder),d["games"],poses)
    _write(ROOT/"results.json",results)


def movie():
    out=exam.ROOT/"4083"
    for role in ("stock","tracking"):
        folder,k=SOURCES[role]
        exam.full.finished(k,folder=folder)
        label="Ordinary controller" if role=="stock" else "Earlier joint tracking"
        proof.audit.movie(folder/(k+".json.gz"),out/role,label+"  |  New measured opening",shot=SHOT)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=(*SOURCES,"report","movie"))
    s=p.parse_args().stage
    if s=="report":report()
    elif s=="movie":movie()
    else:audit(s)
