import json
from pathlib import Path
import subprocess
import numpy as np
import pytest

from scripts.continual import midflight_memory as run, midflight_memory_score as grade


@pytest.mark.parametrize('generic',[True,False])
def test_js_learning_after_each_command_matches_numpy(generic):
    initial = (run.Generic() if generic else run.base.SimulationProfile()).save()
    rng = np.random.default_rng(1459)
    inputs = []
    memory = grade.History()
    memory.shared = (run.Generic() if generic else run.base.SimulationProfile()).model
    expected = []
    for _ in range(2):
        memory.begin()
        samples = []
        for i in range(23):
            q,u = rng.normal(0,.22,(2,3))
            samples.append([q.tolist(),u.tolist()])
            expected.append(memory.shared.w.copy())
            memory.observe(q)
            memory.accept(u)
        inputs.append(samples)
    js = """
    const input=JSON.parse(require('fs').readFileSync(0,'utf8'));
    const {Observer}=require('./scripts/continual/position_response.cjs');
    const p=new Observer(input.prior,false), out=[];
    for(const items of input.samples){
      p.reset();
      for(const [q,u] of items){out.push(p.w.slice());p.observe(q);p.accept(u);}
    }
    process.stdout.write(JSON.stringify(out));"""
    data = json.dumps(dict(prior=initial,samples=inputs))
    values = json.loads(subprocess.check_output(['node','-e',js],input=data,text=True))
    np.testing.assert_allclose(values,expected,rtol=0,atol=1.e-10)


def test_generic_keeps_precision_and_reinitialization():
    p = run.Generic()
    np.testing.assert_allclose(p.model.p,run.base.SimulationProfile().model.p)
    p.model.w *= .94
    np.testing.assert_array_equal(run.Generic(p.save()).model.w,p.model.w)
    with run.setting('generic'):
        assert run.base.SimulationProfile is run.Generic
    assert run.base.SimulationProfile is not run.Generic
