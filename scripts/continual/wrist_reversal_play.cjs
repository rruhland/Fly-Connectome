"use strict";
// CL1828. Adapt the fraction of usable rate at this read before all old limiters.
const actor = require("./landing_play.cjs");
const {Policy} = require("./shared_opening.cjs");
const base = require("./rate_feedback.cjs");
const {clamp} = require("./execution_memory.cjs");
const read = Policy.prototype.read, rates = base.rates;
let extra, law, first, index, note;
Policy.prototype.read = function(...args) {
  extra = read.apply(this, args);
  return extra;
};
base.rates = function(h, speed, ratio, body, origin, u, v, limit) {
  const old = rates(h, speed, ratio, body, origin, u, v, limit);
  if (!law) return old;
  if (first === null) first = h+60*.06*speed/9.81;
  const lead = first-index++;
  const b = law.knots.map(t => Math.exp(-.5*((lead-t)/1.15)**2));
  const den = Math.max(1, b.reduce((a, r) => a+r, 0));
  const raw = body.map((response, j) => {
    const left = Math.max(-8, v[j]-limit), right = Math.min(8, v[j]+limit);
    const normal = clamp(Math.round(old.raw[j]+extra+.32*v[j]-.10*u[j]), left, right);
    const x = [1, clamp((response-.45)/.32, -1.5, 1.5), u[j]/24, v[j]/8];
    const a = x.reduce((s, val, k) => s+val*b.reduce((sum, t, i) => sum+t/den*law.w[i][j][k], 0), 0);
    const fraction = Math.tanh(a);
    const desired = Math.round(normal+fraction*(fraction>0?right-normal:normal-left));
    return desired-.32*v[j]+.10*u[j]-extra;
  });
  note = raw.map((r, i) => r-old.raw[i]);
  return {...old, raw};
};
function run(role, sample) {
  if (role && !role.pause) {
    first = law = null;
    index = 0;
  }
  if (sample?.fromReady) law = sample.fromReady.cell.timing;
  note = null;
  const out = actor.run(role, sample);
  if (!note) return out;
  return {...out, timed:note, driveChange:out.driveChange.map((v, j) => v+note[j])};
}
module.exports = {run};
if (require.main === module) require("node:readline").createInterface({input:process.stdin}).on("line", line => {
  const {role, sample} = JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role, sample))+"\n");
});
