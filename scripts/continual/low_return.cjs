"use strict";
// CL1910. Simulation-only adapter. Shift once at the verified public prefix.
const actor = require("./motion_return.cjs");
const {Observer} = require("./position_response.cjs");
const rate = require("./rate_feedback.cjs");
const rates = rate.rates, observe = Observer.prototype.observe;
let pos, start, weights, index, phase;
Observer.prototype.observe = function(q,...rest) {
  pos=q;
  return observe.call(this,q,...rest);
};
rate.rates = function(h,speed,ratio,body,origin,u,v,limit) {
  const out = rates(h,speed,ratio,body,origin,u,v,limit);
  if (!weights) return out;
  phase = index===0 ? -h : phase+1;
  if (index++ < start.index) return out;
  const a = actor.predict(phase, weights, body, origin, u, pos);
  const b = actor.predict(phase-start.shift, weights, body, origin, u, pos);
  return {...out,raw:out.raw.map((r,i)=>r+(b[i]-a[i]))};
};
function run(role,sample) {
  if (role && !role.pause) {
    pos=start=weights=phase=null;
    index=0;
  }
  if (sample?.fromReady) {
    const cell=sample.fromReady.cell;
    weights=cell.phaseWeights;
    start=cell.lowReturn;
    if (!Number.isInteger(start.index)||start.index<0||
        !Number.isFinite(start.shift)||Math.abs(start.shift)>1) throw Error("Bad phase revision");
  }
  return actor.run(role,sample);
}
module.exports={run};
if(require.main===module) require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample} = JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
