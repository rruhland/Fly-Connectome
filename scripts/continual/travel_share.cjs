"use strict";
// CL1906. Re-render the same elbow + wrist rule using only current proposals.
const actor = require("./depth_rescue.cjs");
const {Policy} = require("./shared_opening.cjs");
const {bounded} = require("./stopping_play.cjs");
const {clamp} = require("./execution_memory.cjs");
const base = require("./rate_feedback.cjs");
const rates = base.rates, read = Policy.prototype.read;
let extra;
Policy.prototype.read = function(...args) {
  extra = read.apply(this, args);
  return extra;
};
base.rates = function(h, speed, ratio, body, origin, u, v, limit) {
  const out = rates(h, speed, ratio, body, origin, u, v, limit);
  const room = 34 + u[0] + Math.min(0, origin[0]);
  const weight = clamp((20-room)/12, 0, 1);
  const raw = out.raw.map((r, i) => {
    const bias = extra + .32*v[i] - .10*u[i];
    const proposed = bounded(clamp(Math.round(r+bias), v[i]-limit, v[i]+limit), u[i], origin[i]);
    if (i === 0 || proposed >= 0) return r;
    const capped = Math.max(-4, proposed);
    return Math.round(capped - weight*(8+capped)) - bias;
  });
  // The downstream motor still projects acceleration, position and camera age.
  return {...out, raw};
};
if (require.main === module) require("node:readline").createInterface({input:process.stdin}).on("line", line=>{
  const {role, sample} = JSON.parse(line);
  process.stdout.write(JSON.stringify(actor.run(role, sample))+"\n");
});
