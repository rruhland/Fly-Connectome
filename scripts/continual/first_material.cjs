"use strict";
// CL1931. Apply CL1926 to incoming camera and encoder observations.
const actor = require("./motion_return.cjs");
const {Observer} = require("./position_response.cjs");
const base = require("./rate_feedback.cjs");
const {step,clamp} = require("./execution_memory.cjs");
const rates = base.rates, observe = Observer.prototype.observe;
let clock, weights, change, error;
Observer.prototype.observe = function(q,...args) {
  change = q.map((v,j)=>this.last?v-this.last[j]:0);
  const predicted = observe.call(this,q,...args);
  error = change.map((v,j)=>v-predicted[j]);
  return predicted;
};
base.rates = function(h,speed,ratio,body,origin,u,v,limit) {
  const out = rates(h,speed,ratio,body,origin,u,v,limit);
  if (!weights) return out;
  clock = clock===null ? -h : clock+1;
  const f = Array.from({length:6},(_,j)=>Math.exp(-.5*((clock+7-2*j)/1.5)**2)/1.85);
  const w = weights;
  const raw = out.raw.map((x,j)=>{
    const z = clamp((body[j]-.45)/.32,-1.5,1.5);
    const residual = f.reduce((a,r,i)=>a+r*(w[i]+z*w[i+6]),0);
    return x+residual+w[12]*v[j]/8+w[13]*change[j]/(8*step)+w[14]*clamp(error[j]/(2*step),-2,2);
  });
  return {...out,raw};
};
function run(role,sample) {
  if (role && !role.pause) clock = weights = null;
  if (sample?.fromReady) weights = sample.fromReady.cell.earlier;
  return actor.run(role,sample);
}
module.exports = {run};
if (require.main===module) require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample} = JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
