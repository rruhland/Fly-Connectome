"use strict";
// CL1812. Keep ordinary measurements, optical decisions, braking and stop.
// Read the response only after the observer has seen the latest encoder.
const actor = require("./table_observer.cjs");
const {Policy} = require("./shared_opening.cjs");
const {Observer} = require("./position_response.cjs");
const {Joint} = require("./joint_moments.cjs");
const base = require("./rate_feedback.cjs");
const {step, clamp} = require("./execution_memory.cjs");
const before = Joint.prototype.before, observe = Observer.prototype.observe;
const read = Policy.prototype.read, rates = base.rates;

let law, effect, model, previous, position, original, note, clock;
Joint.prototype.before = function (...args) {
  effect = this.effect;
  return before.apply(this, args);
};
Observer.prototype.observe = function (q, ...args) {
  previous = this.last ?? q;
  position = q;
  model = this;
  return observe.call(this, q, ...args);
};
Policy.prototype.read = function (...args) {
  original = read.apply(this, args);
  return original;
};

class Clock {
  update(effect, h, ratio, observer, law) {
    if (effect.count >= 1 && effect.last) {
      this.request = effect.last;
      if (effect.count === 1 && effect.ratio != null) this.revised = true;
    }
    if (!this.revised || this.skip || ratio <= .71 || h > -.5) return false;
    const now = effect.tick/60;
    const speed = -60 * this.request.incoming / 9.81;
    if (!this.taps) {
      if (speed < 8) {
        this.skip = true;
        return false;
      }
      this.taps = law.generic ?? [0, 1, 2].map(i => observer.read(i));
      this.period = Math.min(12, speed);
      this.phase = 30 * (now - this.request.time) / this.period;
      this.entry = now;
    } else {
      this.phase += 30 * (now - this.last) / this.period;
      const target = clamp(speed, 6, 12);
      const diff = 30 * (now - this.request.time) / target - this.phase;
      this.phase += .25 * (diff - Math.floor(diff + .5));
      this.period += .25 * (target - this.period);
    }
    this.decay = Math.exp(-6 * (now - this.entry));
    this.last = now;
    return true;
  }

  drive(w, body, origin, u, v, pos, last) {
    const t = 2 * Math.PI * this.phase;
    const scale = (this.period - 9) / 3;
    const avg = (u[0] + u[1] + u[2]) / 3;
    return this.taps.map((taps, i) => {
      let real = 0, imag = 0;
      taps.forEach((weight, k) => {
        const angle = t + 2 * Math.PI * (k + 1) / this.period;
        real += weight * Math.cos(angle);
        imag += weight * Math.sin(angle);
      });
      const x = [1, Math.cos(t), Math.sin(t), real, imag, scale*real, scale*imag,
                 this.decay, this.decay*Math.cos(t), clamp((body[i]-.45)/.32,-1.5,1.5),
                 u[i]/24, v[i]/8, (u[i]-avg)/8, clamp((origin[i]+u[i]-pos[i]/step)/16,-2,2),
                 (pos[i]-last[i])/(8*step)];
      return x.reduce((sum, f, j) => sum + f * w[j], 0);
    });
  }
}

base.rates = function (h, speed, ratio, body, origin, u, v, limit) {
  const out = rates(h, speed, ratio, body, origin, u, v, limit);
  if (!law || !clock.update(effect, h, ratio, model, law)) return out;
  const raw = clock.drive(law.w, body, origin, u, v, position, previous);
  const change = raw.map((d, i) => d - out.raw[i] - original);
  note = {driveChange: change, discovery: {raw, phase: clock.phase, period: clock.period, taps: clock.taps}};
  // CL1667 adds the ordinary fitted term after this callback.
  return {...out, raw: raw.map(d => d - original)};
};

function run(role, sample) {
  note = null;
  if (role && !role.pause) {
    law = null;
    clock = new Clock();
  }
  if (sample?.fromReady) law = sample.fromReady.cell;
  const out = actor.run(role, sample);
  return note ? {...out, ...note} : out;
}
module.exports = {run, Clock};
if (require.main === module) require("node:readline").createInterface({input:process.stdin}).on("line", line => {
  const {role, sample} = JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role, sample)) + "\n");
});
