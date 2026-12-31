// Offline cross-check only. No dependency beyond Node's built-ins.
"use strict";
const fs=require("node:fs");
const assert=require("node:assert/strict");
const path=require("node:path");
require("./personal_court143.js");
const {histories,Court}=globalThis.personalCourt143;
const root="artifacts/cl2143_personal_court";
const data=JSON.parse(fs.readFileSync(path.join(root,"example.json"),"utf8"));
const bytes=fs.readFileSync(path.join(root,process.argv[3]==="canonical"?"canonical.wasm":"practice.wasm"));
const sim=new Court(data,bytes);
const out=process.argv[2];
const rec=histories(data.prior,data.paths);
const {user,system}=process.cpuUsage();
assert.equal(rec.steps.length,19);
assert.throws(()=>histories(data.prior,[{...data.paths[0],sampled:[0,1]}]));
assert.throws(()=>sim.room(rec.steps[0],0,8,1));
assert.throws(()=>sim.offer({...rec.steps[0],response:Array(99).fill(NaN)},0,0,0,0,Array(10).fill(0)));
assert.throws(()=>sim.offer({...rec.steps[0],response:Array(99).fill(5)},0,0,0,0,Array(10).fill(0)));
const f=fs.openSync(path.join(out,"simulation.bin"),"wx");
for(const n of [0,10,18]) for(let h=0;h<2;h++) for(let role=0;role<3;role++) {
  const snapshot=rec.steps[n], panel=sim.panel(snapshot,h,role);
  for (const r of panel){
    const extra=new Float64Array(480);
    extra.set(r.events.flat());
    for (const a of [r.score,r.skill,r.readings,r.physical,extra,r.held]) {
      const y=a instanceof Float64Array?a:new Float64Array(a);
      const b=fs.writeSync(f,y);
      assert.equal(b,8*a.length);
    }
  }
}
fs.closeSync(f);
const cost=process.cpuUsage();
fs.writeFileSync(path.join(out,"browser.json"),JSON.stringify({...rec,
    node:process.version,cpu:(cost.user+cost.system)/1e6,fit:(user+system)/1e6}),{flag:"wx"});
