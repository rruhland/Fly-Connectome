"use strict";
// CL1827. The CL1818 governor, all existing brakes and the CL1812 observer stay in place.
require("./cycle_reserve_govern.cjs");
const motor = require("./bounce_discovery_play.cjs");
const {clamp} = require("./execution_memory.cjs");
const {Clock} = motor;
const update = Clock.prototype.update, drive = Clock.prototype.drive;
let proof;
Clock.prototype.update = function(effect, h, ratio, observer, law) {
  if (!update.call(this, effect, h, ratio, observer, law)) return false;
  this.initial ??= this.period;
  this.ramp = clamp((this.last-this.entry)*30/this.initial, 0, 1);
  this.law = law.slew;
  return true;
};
Clock.prototype.drive = function(w, body, origin, u, v, pos, last) {
  const [mode, gain, lead] = this.law;
  const phase = this.phase;
  this.phase += lead*this.ramp/this.period;
  const raw = drive.call(this, w, body, origin, u, v, pos, last);
  this.phase = phase;
  const previous = this.previous;
  this.previous = v.slice();
  proof = {ramp:this.ramp, base:raw};
  if (!this.ramp || !gain) return raw;
  if (!previous || (mode !== "shared" && mode !== "axis")) throw Error("Invalid rate memory");
  const target = raw.map((x,i) => clamp(x+.32*v[i]-.10*u[i], Math.max(-8,v[i]-4), Math.min(8,v[i]+4)));
  const change = target.map((x,i) => x-2*v[i]+previous[i]);
  const common = (change[0]+change[1]+change[2])/3;
  return target.map((x,i) => x-gain*this.ramp*(mode==="shared"?common:change[i])-.32*v[i]+.10*u[i]);
};
function run(role, sample) {
  proof = null;
  const out = motor.run(role, sample);
  return proof ? {...out, slew:proof} : out;
}
module.exports = {run};
if (require.main === module) require("node:readline").createInterface({input:process.stdin}).on("line", line => {
  const {role, sample} = JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role, sample)) + "\n");
});
