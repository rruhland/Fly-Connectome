from pathlib import Path

from scripts.experimental import tt556_relative_replication as D
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_fixed_model_and_physical_registry_separation():
    p=D.seal();d=p["decks"]["fresh"]
    h=set(d["continuation_ids"]);measurements={a["id"] for a in d["assessment"]}
    trained={r["id"] for r in D.F.R.seal()["assignments"]}
    retention={r["id"]for r in _read(Path(p["prior_assessment"]))["assessment"]}
    assert len(measurements)==24 and len(h)>=12 and len(p["prior_sources"])==24
    assert measurements.isdisjoint(h|trained|retention)
    assert all(n%16==p["residue"]for n in measurements|h)
    assert len(set(d["physical_fingerprints"].values()))==len(measurements|h)
    assert _hash(D.F.TRAIN)==p["pins"][str(D.F.TRAIN)]


def test_no_change_stock_native_parity():
    r=_read(D.SENTINEL)
    assert r["protocol_sha256"]==_hash(D.PLAN)
    assert all(r["match"].values()) and r["signed_controls"]>0
    assert r["current_odd_images"]==0


def test_reached_threshold_paired_counts_not_two_unpaired_percentages():
    def case(id_,width,a,b):
        return dict(id=id_,width=width,scores=[a,b],delta=b-a,trajectory=[],
                    paired=dict(exact_receipts=[],first_playable=None))
    p=D.compare([case(1,"compact",0,5),case(2,"lateral",10,6)],"fresh")
    assert p['wins']==1 and p["losses"]==1
    assert p['threshold5']==dict(both=1,gained=1,lost=0,neither=0)
    assert p['threshold10']==dict(both=0,gained=0,lost=1,neither=1)
