"use strict";
// CL1818. Same CL1812 average motor with only the phase advance bound.
const motor = require("./bounce_discovery_play.cjs");
const {clamp} = require("./execution_memory.cjs");
const update = motor.Clock.prototype.update;
motor.Clock.prototype.update = function (...args) {
  const previous = this.phase;
  if (!update.apply(this, args)) return false;
  if (previous != null) this.phase = previous + clamp(this.phase-previous, 1/12, 1/8);
  return true;
};
if (require.main === module) require("node:readline").createInterface({input:process.stdin}).on("line", line => {
  const {role, sample} = JSON.parse(line);
  process.stdout.write(JSON.stringify(motor.run(role, sample)) + "\n");
});
