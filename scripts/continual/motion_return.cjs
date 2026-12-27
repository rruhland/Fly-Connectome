"use strict";
// CL1909. Camera forecast and arriving joint measurements are the only inputs.
const actor = require("./depth_rescue.cjs");
const {Observer} = require("./position_response.cjs");
const {Policy} = require("./shared_opening.cjs");
const {step, clamp} = require("./execution_memory.cjs");
const base = require("./rate_feedback.cjs");
const rates = base.rates, read = Policy.prototype.read, observe = Observer.prototype.observe;
let extra, pos, phase, weights, note;
Observer.prototype.observe = function(q, ...args) {
  pos = q;
  return observe.call(this, q, ...args);
};
Policy.prototype.read = function(...args) {
  extra = read.apply(this, args);
  return extra;
};
function predict(t, w, body, origin, u, pos) {
  const f = Array.from({length:10},(_,k)=>Math.exp(-.5*((t+7.5-2*k)/1.15)**2)/1.45);
  return body.map((b,i)=>{
    const z = clamp((b-.45)/.32,-1.5,1.5);
    const error = clamp((origin[i]+u[i]-pos[i]/step)/16,-2,2);
    return f.reduce((a,r,k)=>a+r*(w[k]+z*w[10+k]+error*w[20]),0);
  });
}
base.rates = function(h, speed, ratio, body, origin, u, v, limit) {
  const out = rates(h, speed, ratio, body, origin, u, v, limit);
  if (!weights) return out;
  phase = phase===null ? -h : phase+1;
  const next = predict(phase, weights, body, origin, u, pos);
  note = {phase, next};
  // CL1667 applies its old bias after this call, then projects into rate limits.
  const raw = next.map((d,i)=>d-extra-.32*v[i]+.10*u[i]);
  return {...out, raw};
};
function run(role,sample) {
  if (role && !role.pause) phase = weights = pos = null;
  if (sample?.fromReady) weights = sample.fromReady.cell.phaseWeights;
  note = null;
  const out = actor.run(role,sample);
  return note ? {...out,rateField:note} : out;
}
module.exports = {run,predict};
if (require.main===module) require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample} = JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
