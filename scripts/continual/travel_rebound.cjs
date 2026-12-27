"use strict";
// CL1857. Use the public response model from the existing Ready procedure.
const actor = require("./landing_play.cjs");
const base = require("./rate_feedback.cjs");
const {Policy} = require("./shared_opening.cjs");
const {clamp} = require("./execution_memory.cjs");
const read = Policy.prototype.read, ordinary = base.rates;
let lag, w, extra, first, index, detail;
Policy.prototype.read = function(...args) {
  extra = read.apply(this, args);
  return extra;
};
base.rates = function(h, speed, ratio, body, origin, u, v, limit) {
  const old = ordinary(h, speed, ratio, body, origin, u, v, limit);
  if (!w) return old;
  if (first === null) first = h-33*speed/9.81;
  const eta = first + 60*.62*speed/9.81 - index++;
  const blend = clamp(w[0],0,1)*clamp((w[1]-eta)/2.4+.5,0,1);
  const raw = body.map((response, i) => {
    const left = Math.max(2.5, eta+60*Math.sqrt(.10/9.81)-lag[i]);
    const room = 34+Math.min(origin[i],0)+u[i];
    const term = w[3]+w[6]*(lag[i]-2.6)+w[7]*(speed-2.05)/.3+
      w[8]*clamp((eta-lag[i])/3,-1,1)+w[9+i]-w[2]*room/left+
      w[4]*clamp((response-.45)/.32,-1.5,1.5)+.10*u[i]+(w[5]-2.56)*v[i]/8;
    return (1-blend)*old.raw[i]+blend*(term-extra);
  });
  detail = {eta, blend, lag, raw};
  return {...old, raw};
};
function run(role, sample) {
  if (role && !role.pause) {
    w = first = lag = null;
    index = 0;
  }
  if (sample?.fromReady) {
    const {cell, state} = sample.fromReady;
    w = cell.travel;
    lag = [0,8,16].map(j=>{
      const a = state.slice(j,j+8);
      const d = clamp(a.reduce((s,x)=>s+x,0),.3,2);
      return clamp(a.reduce((s,x,k)=>s+(k+1)*x,0)/d,1,5);
    });
  }
  detail = null;
  const out = actor.run(role,sample);
  return detail ? {...out, available:detail} : out;
}
module.exports = {run};
if (require.main === module) require("node:readline").createInterface({input:process.stdin}).on("line", line=>{
  const {role,sample} = JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
