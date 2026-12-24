from pathlib import Path
import subprocess


def test_original_encoder_control_and_unchanged_rigid_motion():
    subprocess.run(['node','-e',"""
      const assert=require("node:assert/strict");
      const {learner,pending,derivative,conditional}=require("./scripts/continual/face_policy.cjs");
      const {Surface,lever}=require("./scripts/continual/face_response.cjs");
      const {direct,actor}=require("./scripts/continual/joint_moments.cjs");
      const {ready,degrees}=require("./scripts/continual/delayed_contacts.cjs");
      const {encoder,add,dot}=require("./scripts/continual/action_identity.cjs");
      const raw=require("node:fs").readFileSync("artifacts/cl745_tool_control/part-0.json.gz");
      const rows=JSON.parse(require("node:zlib").gunzipSync(raw));
      for(const r of rows.filter(x=>x.role==="encoder")) {
        const {policy}=learner("encoder");
        const old=actor("online");
        for(const t of r.trace) {
          const q=encoder(add(ready,t.measured,1/degrees));
          const {coef,...actual}=policy(t.obs,q);
          assert.ok(!coef.some(Boolean));
          assert.deepEqual(actual,old(t.obs,q));
          assert.deepEqual(JSON.parse(JSON.stringify(actual.issued)),t.issued);
        }
      }
      const s=new Surface("online");
      for(let i=0;i<10;i++) s.add(i/30,[i/4,i/10,0],[]);
      const w=Array(3).fill([0,.3,.5,.2,0,0,0,0]);
      const u=Array(3).fill([.3,.2,.1,0,0,0,0,0]);
      const args=[w,u,[1,2,3],2.3,1,.12];
      assert.deepEqual(conditional(s,...args),direct(...args));
      s.coef=[-.5,-.5,-.3,-.2,.1,.1,0,0];
      const taps=derivative(s.coef);
      assert.ok(Math.abs(taps.reduce((x,y)=>x+y)-1)<1.e-10);
      const dz=dot(lever,w.map((x,i)=>dot(x.slice(1),u[i])));
      assert.ok(Math.abs(pending(s,taps,w,u,.5)-s.speed(dz)/1000)<1.e-12);
    """],cwd=Path(__file__).resolve().parents[1],check=True)
