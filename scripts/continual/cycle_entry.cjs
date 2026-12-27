"use strict";
// CL1869. Preserve the CL1774 landing feedback through CL1818's own entry test.
require("./cycle_reserve_govern.cjs");
const actor = require("./bounce_discovery_play.cjs");
const base = require("./rate_feedback.cjs");
const {Policy} = require("./shared_opening.cjs");
const {clamp} = require("./execution_memory.cjs");
const read = Policy.prototype.read, previousRate = base.rates;
const update = actor.Clock.prototype.update;
let law, side, prior, switched, correction;
actor.Clock.prototype.update = function(...args) {
  switched = update.apply(this,args);
  return switched;
};
Policy.prototype.read = function(h,speed,ratio,body,origin,obs,...args) {
  if (law && side===null) for (const m of obs.samples) {
    if (!m) continue;
    if (prior && m.t>prior.t && m.vz>0) {
      side = clamp((m.y+.25*(m.y-prior.y)/(m.t-prior.t))/.065, -1.5,1.5);
      break;
    }
    prior = m;
  }
  return read.call(this,h,speed,ratio,body,origin,obs,...args);
};
base.rates = function(h,speed,ratio,body,origin,u,v,limit) {
  const out = previousRate(h,speed,ratio,body,origin,u,v,limit);
  if (!law || switched) return out;
  const b = [8,4,1,-2].map(t=>Math.exp(-.5*((h-t)/1.85)**2));
  const denom = Math.max(1,b.reduce((a,x)=>a+x,0));
  const pos = origin.reduce((a,x)=>a+x,0)/42;
  correction = body.map((r,i)=>{
    const y = Array.from({length:5},(_,j)=>b.reduce((a,z,k)=>a+z/denom*law[k][i][j],0));
    return clamp(y[0]+y[1]*pos+y[2]*(side??0),-14,14)+y[3]*clamp((r-.45)/.32,-1.5,1.5)+y[4]*v[i]/8;
  });
  return {...out,raw:out.raw.map((r,i)=>r+correction[i])};
};
function run(role,sample) {
  if (role&&!role.pause) law=side=prior=null;
  switched=false;
  correction=null;
  if (sample?.fromReady) law=sample.fromReady.cell.landing;
  const out=actor.run(role,sample);
  return correction ? {...out,driveChange:correction,projectedY:side} : out;
}
module.exports = {run};
if(require.main===module) require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
