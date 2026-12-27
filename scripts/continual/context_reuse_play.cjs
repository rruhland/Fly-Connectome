"use strict";
// CL1820. Only the clock, observed optical path and joint state enter this readout.
const actor = require("./table_observer.cjs");
const {Policy} = require("./shared_opening.cjs");
const base = require("./rate_feedback.cjs");
const {clamp} = require("./execution_memory.cjs");
const read = Policy.prototype.read, rates = base.rates;
let law, previous, side, first, index, extra, note;

Policy.prototype.read = function(h, speed, ratio, body, origin, obs, ...args) {
  extra = read.call(this, h, speed, ratio, body, origin, obs, ...args);
  if (!law || side !== null) return extra;
  for (const m of obs.samples) {
    if (!m) continue;
    if (previous && m.t > previous.t && m.vz > 0) {
      side = clamp((m.y+.250*(m.y-previous.y)/(m.t-previous.t))/.065, -1.5, 1.5);
      break;
    }
    previous = m;
  }
  return extra;
};

base.rates = function(h, speed, ratio, body, origin, u, v, limit) {
  const old = rates(h, speed, ratio, body, origin, u, v, limit);
  if (!law) return old;
  if (first === null) first = h-33*speed/9.81;
  const lead = (first-index++)/clamp(speed/2.05, .85, 1.15);
  const b = law.centers.map(t => Math.exp(-.5*((lead-t)/1.40)**2));
  const denom = Math.max(1, b.reduce((s, a) => s+a, 0));
  const pos = origin.reduce((s, a) => s+a, 0)/42;
  const raw = body.map((r, i) => {
    const x = [1, (speed-2.05)/.30, pos, side ?? 0, clamp((r-.45)/.32, -1.5, 1.5), u[i]/24, v[i]/8];
    return x.reduce((s, a, k) => s+a*b.reduce((sum, v, j) => sum+v/denom*law.w[j][i][k], 0), 0);
  });
  // Shared opening adds extra later. Preserve that interface and its independent bounds.
  const change = raw.map((v, i) => v-old.raw[i]-extra);
  note = {driveChange:change, projectedY:side, descent:{lead, raw}};
  return {...old, raw:raw.map(a => a-extra)};
};

function run(role, sample) {
  if (role && !role.pause) {
    first = previous = side = law = null;
    index = 0;
  }
  if (sample?.fromReady) law = sample.fromReady.cell;
  note = null;
  const out = actor.run(role, sample);
  return note ? {...out, ...note} : out;
}
module.exports = {run};
if (require.main === module) require("node:readline").createInterface({input:process.stdin}).on("line", line => {
  const {role, sample} = JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role, sample))+"\n");
});
