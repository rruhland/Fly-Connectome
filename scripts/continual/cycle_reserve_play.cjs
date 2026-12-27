"use strict";
// CL1818. Only the learned pitch law and its phase change. The CL1812 observer,
// command limits, timing and brake paths run in the same order as before.
const ordinary = require("./bounce_discovery_play.cjs");
const {clamp} = require("./execution_memory.cjs");
const {Clock} = ordinary;
const update = Clock.prototype.update, drive = Clock.prototype.drive;
let shaft, proof;
Clock.prototype.update = function (effect, h, ratio, observer, law) {
  const old = this.phase;
  if (!update.call(this, effect, h, ratio, observer, law)) return false;
  if (!law.reserve) return true;
  if (old != null) this.phase = old + clamp(this.phase-old, 1/12, 1/8);
  const lead = Math.max(0, this.request.time - effect.tick/60);
  const offset = shaft ? shaft.y + shaft.vy*(lead + this.period/30) : null;
  let value = offset == null ? 0 : clamp(-offset/.060, -1, 1);
  switch (law.reserve) {
    case "constant": value = .5; break;
    case "reverse": value = -value; break;
    case "zero": value = 0; break;
    case "active": break;
    default: throw Error("Unknown intervention");
  }
  this.bias ??= 0;
  this.bias += (value-this.bias)/3;
  proof = {offset, value, signal: this.bias};
  return true;
};
Clock.prototype.drive = function (w, ...args) {
  const raw = drive.call(this, w, ...args);
  return proof ? raw.map(x => x + w[15]*this.bias) : raw;
};

function run(role, sample) {
  proof = null;
  shaft = (sample?.obs ?? sample)?.shaft;
  const out = ordinary.run(role, sample);
  return proof ? {...out, reserve: proof} : out;
}
module.exports = {run};
if (require.main === module) require("node:readline").createInterface({input:process.stdin}).on("line", line => {
  const {role, sample} = JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role, sample)) + "\n");
});
