"use strict";
// CL1916. Same Ready and measured response, replace rates from the first optical low.
const actor = require("./motion_return.cjs");
const {Joint} = require("./joint_moments.cjs");
const {clamp} = require("./execution_memory.cjs");
const {Policy} = require("./shared_opening.cjs");
const base = require("./rate_feedback.cjs");
const before = Joint.prototype.before, read = Policy.prototype.read, rates = base.rates;
let effect, extra, phase, w, switched;
Joint.prototype.before = function(...args) {
  effect = this.effect;
  return before.apply(this,args);
};
Policy.prototype.read = function(...args) {
  extra = read.apply(this,args);
  return extra;
};
base.rates = function(h,speed,ratio,body,origin,u,v,limit) {
  const out = rates(h,speed,ratio,body,origin,u,v,limit);
  phase = phase===null ? -h : phase+1;
  if (!w || (!switched && effect.count<1)) return out;
  switched = true;
  const f = Array.from({length:15},(_,i)=>Math.exp(-.5*((phase+3.-i*1.5)/1.05)**2)/1.7);
  const raw = body.map((b,j)=>{
    const z = clamp((b-.45)/.32,-1.5,1.5);
    return f.reduce((a,r,i)=>a+r*(w[i]+z*w[i+15]),0)-extra-.32*v[j]+.10*u[j];
  });
  return {...out,raw};
};
function run(role,sample) {
  if (role && !role.pause) {
    w = phase = null;
    switched = false;
  }
  if (sample?.fromReady) w = sample.fromReady.cell.shared;
  const out = actor.run(role,sample);
  return switched ? {...out,sharedPhase:phase} : out;
}
module.exports = {run};
if (require.main===module) require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample} = JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
