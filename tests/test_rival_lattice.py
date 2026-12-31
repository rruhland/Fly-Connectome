from pathlib import Path
import json
import numpy as np

from scripts.continual import rival_lattice_transfer as job


def test_symmetric_probes_and_nominal_case():
    z=job.policy.fields(np.random.default_rng(197683))
    np.testing.assert_allclose(z.sum(0),0.,atol=1.e-10)
    np.testing.assert_array_equal(z[0],np.zeros(11))
    d=dict(np.load(job.train.PRACTICE))
    assert len(d["f"])==192
    assert np.array_equal(d["f"][::6,1:].repeat(6,axis=0),d["f"][:,1:])
    assert d["legal"][:,0].sum()==127 and d["legal"][::6,0].sum()==30
    assert np.all(d["exit"][:,:,1][d["legal"].astype(bool)]>0.)


def test_leave_out_the_whole_game():
    bank=dict(np.load(job.BANK))
    d=dict(np.load(job.train.PRACTICE))
    b=job.fit.build(d)
    for k in bank:
        np.testing.assert_allclose(b[k],bank[k])
    i=bank["games"][0]
    a=job.fit.Readout(bank,i)
    bank["y"][bank["games"]==i]+=10.
    other=job.fit.Readout(bank,i)
    np.testing.assert_array_equal(a.y,other.y)
    assert len(a.x)<len(bank["games"])-5
    p=dict(np.load(job.PILOT))
    kind,scale=job.selected(p)
    assert isinstance(kind,int) and (kind,scale)==(2,3.)
    np.testing.assert_array_equal(p["legal"][:,0],d["legal"][:,0])


def test_transfer_and_pins():
    result=job.history.read(job.OUT)
    for s in [result,*[json.loads((job.ROOT/k).read_bytes()) for k in ("pilot.json","practice.json")]]:
        assert all(job.history.digest(Path(path))==v for path,v in s["pins"].items())
    limits=np.array(job.history.read(job.study.old.OUT)["limits"])
    model=job.study.model(set())
    reader=job.fit.Readout(dict(np.load(job.BANK)))
    for key,n,targets in (("earlier",21,[19,20]),("recent",29,[20,23])):
        rows=result[key]["rows"]
        assert len(rows)==n
        v=np.array([[x["grades"][0]["win"] for x in r["physical"]] for r in rows])
        assert v.sum(0).tolist()==targets and (v[:,1]>=v[:,0]).all()
        for r in rows:
            f,ref,q=map(np.asarray,(r["f"],r["ref"],r["q"]))
            code=model.read(f,ref,*job.last.OPTION)
            u=job.pilot.motions(reader,f,ref,q,code,limits,[(0,0.),(2,3.)])
            assert np.max(abs(u))<=.8
            np.testing.assert_allclose(u,r["commands"],rtol=0.,atol=1.e-10)
