"""In-memory, small fixed actuator cases. No device or external data."""
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

from scripts.continual import personal_court143_score as score
from scripts.continual.personal_court143_score import fast,lab,precise,ROOT


def read(path):
    return json.loads(path.read_bytes())


def test_inputs_and_compiled_sources():
    for p in (lab.BUILD,precise.REPORT,score.OUT):
        d=read(p)
        assert d["pins"]==fast.delivery.pins(map(Path,d["pins"]))
    assert read(lab.BUILD)["source"]==score.sha256(lab.cpp().encode()).hexdigest()
    expected=score.sha256(precise.align(lab.cpp()).encode()).hexdigest()
    assert read(precise.REPORT)["source"]==expected
    assert read(lab.BUNDLE)==json.loads(json.dumps(lab.data(set()),allow_nan=False))


def test_saved_parity_includes_counterexamples():
    d=read(score.OUT)
    for k,c in (("original",20),("sim",0)):
        values=[z for x in d[k].values() for y in x.values() for z in y.values()]
        assert sum(v["verified"] for v in values)==1152*96
        assert sum(v["vs_native"]["offers"] for v in values)==c
        assert not sum(v["vs_native"]["grade"] for v in values)
        assert max(max(v["max_errors"]) for v in values)<1.e-8
    assert d["forecast"]["all"]["n"]==395
    assert d["forecast"]["later"]["n"]==197


@pytest.fixture(scope="module")
def browser():
    return score.browser(True)


def test_every_forecast_and_all_lift_counts(browser):
    web,tapes=browser
    _,d=score.forecast(web)
    saved=read(score.OUT)
    np.testing.assert_allclose(d["later"]["mae"],saved["forecast"]["later"]["mae"],rtol=1.e-12)
    for i,n in enumerate(score.N):
        for j,h in enumerate(score.RANGE):
            for k,r in enumerate(score.ROLES):
                values=score.parse(tapes[i,j,k])[0]
                np.testing.assert_array_equal(values[:,:,1],saved["sim"][str(n)][str(h)][r]["all"])
            np.testing.assert_array_equal(tapes[i,j,0,:,0,25:],tapes[i,j,1,:,0,25:])
            # The stated policy takes no action after expiration.
            for sample in tapes[i,j].reshape(-1,5502):
                assert not sample[25:2521].reshape(96,26)[int(sample[14]):,23:].any()


def test_held_path_and_encoder_reconstruction(browser):
    web,tapes=browser
    inputs=read(lab.BUNDLE)
    response=np.asarray(web["steps"][18]["response"]).reshape((3,3,11))
    info=np.zeros((8,30))
    info[:,2]=2
    d=fast.base.Draw(np.asarray(inputs["physical"][1]),np.tile(response,(8,1,1,1)),info,
                           np.asarray(inputs["lens"]))
    s,m,u,t,e,h=score.parse(tapes[2,1,0])
    i,j=np.unravel_index(np.argmax(s[...,1]),(8,8))
    assert s[i,j,1]>=2
    def replay():
        return score.physics(d,i,j,s[i,j],u[i,j],t[i,j],e[i,j],h[i,j])
    assert max(replay())<1.e-8
    wrong=h[i,j,0]
    try:
        h[i,j,0]+=1.
        with pytest.raises(AssertionError):
            replay()
    finally:
        h[i,j,0]=wrong


def test_prior_is_forecast_before_learning():
    cmd=r"""
    const fs=require("node:fs"), a=require("node:assert/strict");
    require("./scripts/continual/personal_court143.js");
    const {histories}=globalThis.personalCourt143;
    const x=JSON.parse(fs.readFileSync("artifacts/cl2143_personal_court/example.json"));
    const ref=histories(x.prior,x.paths.slice(0,2));
    let p=x.paths[0];
    p.positions[p.positions.length-1][0]+=3;
    const changed=histories(x.prior,x.paths.slice(0,2));
    a.deepEqual(ref.records[0].predictions,changed.records[0].predictions);
    a.deepEqual(ref.steps[0],changed.steps[0]);
    a.notDeepEqual(ref.steps[1],changed.steps[1]);
    a.deepEqual(ref.records[1].predictions[1],changed.records[1].predictions[1]);
    a.throws(()=>histories(x.prior,[{...p,sampled:p.sampled.map(()=>0)}]));
    a.throws(()=>histories(x.prior,[{...p,issued:Array(p.issued.length).fill([0,0,NaN])}]));
    """
    subprocess.run(["node","-e",cmd],check=True)
