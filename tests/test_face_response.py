import json
from pathlib import Path
import subprocess
import numpy as np
from scripts.continual import face_response as study


def test_prediction_delivery_and_offer_boundaries():
    data,_=study.sources()
    records=study.order(data,3)
    bouts=[study.packets(r) for r in records[:3]]
    result=study.predict(bouts)
    for visible,trace in zip(bouts,result,strict=True):
        assert len(visible)==len(trace)
        for p in visible:
            assert all(stamp<=p['now'] for stamp,_ in p['frames'])
    # Removing later observations or the next offer cannot alter any output.
    prefix=study.predict([bouts[0],bouts[1][:32]])
    assert prefix[0]==result[0] and prefix[1]==result[1][:32]
    cold=study.predict([bouts[2]])[0]
    for x,y in zip(cold,result[2],strict=True):
        assert x['online']==y['reset'] and x['encoder']==y['encoder']


def test_save_restore_and_missing_images():
    subprocess.run(['node','-e',"""
      const assert=require("node:assert/strict");
      const {Surface}=require("./scripts/continual/face_response.cjs");
      const s=new Surface("online");
      for(let i=0;i<30;i++) s.add(i/30,[0,i/5,0],[[i/30-.005,[100,150+i,72]]]);
      const memory=s.save();
      const a=new Surface("online",memory),b=new Surface("online",JSON.parse(JSON.stringify(memory)));
      assert.equal(memory.n,1);
      assert.ok(a.coef.some(Boolean));
      const initial=a.coef.slice();
      for(let j=0;j<30;j++) {
        for(const x of [a,b]) x.add(j/30,[0,0,.1*j],[[j/30-.005,null]]);
        assert.equal(a.speed(j/2),b.speed(j/2));
      }
      assert.deepEqual(a.coef,initial);
      assert.throws(()=>a.add(1,[0,0,0],[[1.1,null]]),/Unavailable/);
    """],check=True,cwd=Path(__file__).resolve().parents[1])


def test_regrade_velocity_labels():
    data,hashes=study.sources()
    saved=study.play.read(study.ROOT/'labels.json.gz')
    assert saved['hashes']==hashes
    with study.play.engine('crossing_room') as engine:
        for key in ((73601,False,1),(73908,True,-1)):
            assert study.truth(data[key],engine)==saved['labels'][str(key)]
    results=json.loads((study.ROOT/'results.json').read_text())
    assert results['panels']==study.score(results['records'])['panels']
    assert np.isfinite(results['panels']['all']['online']).all()
