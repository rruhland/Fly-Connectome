"use strict";
// CL809. Retrospective timing audit, one replay at a time. No device I/O.
const {execFileSync} = require("node:child_process");
const {createHash} = require("node:crypto");
const {readFileSync} = require("node:fs");
const {parse, AXES, requireThat} = require("./desk_response.cjs");
const {step} = require("./execution_memory.cjs");
const {replay, intervals, events} = require("./hold_coverage.cjs");

const names = ["observed", "quiet", "single+", "single-", "repeat+", "repeat-"];
const count = x => Math.round(x / step);
const material = x => Math.abs(x) >= 2;
const sum = (rows, f) => rows.reduce((s, r) => s + Number(f(r)), 0);
const byName = (labels, fn) => Object.fromEntries(labels.map((label, i) => [label, fn(i)]));

function triggerLog(tape) {
  const {Recurring} = require("./repeat_settling.cjs");
  const effect = new Recurring(1);
  const log = [];
  for (const [i, r] of tape.entries()) {
    effect.observe(i, count(r.u[0]) * step);
    if (effect.events.length === log.length) continue;
    const direction = effect.direction * effect.events.at(-1).sign;
    const previous = tape[i - 1];
    const gap = count(previous.u[0]) - count(r.q[0]);
    const incoming = count(r.q[0]) - count(previous.q[0]);
    log.push({id: r.id, event: log.length + 1, read_ms: r.t, direction, gap, incoming,
      alreadyMoving: material(incoming) && incoming * direction > 0});
  }
  return log;
}

// Two intervals on one axis. Classify only exact signed displacement matches
// with at least one material observation. Retain the reverse comparison too.
function classify(observed, model) {
  const [x, y] = observed, [a, b] = model;
  if (x + y !== a + b) return "differentNet";
  if (!material(x) && !material(y)) return "small";
  if (x === a && y === b) return "same";
  if (Math.abs(x) < Math.abs(a) && Math.abs(y) > Math.abs(b)) return "later";
  if (Math.abs(x) > Math.abs(a) && Math.abs(y) < Math.abs(b)) return "earlier";
  return "other";
}

function windows(rows) {
  const out = [];
  for (let i = 1; i < rows.length; i++) {
    const prev = rows[i - 1], row = rows[i];
    requireThat(row.id === prev.id && prev.end === row.t, "Nonconsecutive reads");
    for (const [axis, name] of AXES.entries()) {
      const paths = row.d.map((q, j) => [prev.d[j][axis], q[axis]]);
      const labels = paths.slice(1).map(p => classify(paths[0], p));
      out.push({id: row.id, axis: name, times: [prev.t, row.t, row.end],
        held: [prev.held, row.held], wrote: [prev.wrote, row.wrote], paths, labels});
    }
  }
  return out;
}

function timing(rows, model) {
  const labels = ["differentNet", "small", "same", "later", "earlier", "other"];
  const freq = byName(labels, i => sum(rows, r => r.labels[model] === labels[i]));
  return {n: rows.length, material: sum(rows, r => r.paths[0].some(material)),
    exactNet: rows.length - freq.differentNet,
    materialExactNet: rows.length - freq.differentNet - freq.small,
    ...freq};
}

function tally(rows) {
  const forecasts = byName(names, j => {
    const x = e => j ? e.models[j - 1] : e.observed;
    return {
      path: sum(rows, e => Math.abs(x(e))),
      absoluteError: sum(rows, e => Math.abs(x(e) - e.observed)),
      material: sum(rows, e => material(x(e))),
      misses: sum(rows, e => material(e.observed) && !material(x(e))),
      opposite: sum(rows, e => material(e.observed) && material(x(e)) && e.observed * x(e) < 0),
      falseAlarms: sum(rows, e => !material(e.observed) && material(x(e))),
      reversalsInHold: sum(rows, e => e.turns[j])
    };
  });
  return {n: rows.length, ...forecasts};
}

function analyze(tapes, gain) {
  const all = [], pairs = [], triggers = [], attempts = [];
  for (const tape of tapes) {
    const predictions = replay(tape, gain, false);
    const samples = tape.map(({id, t, wrote, u, q}, i) => ({
      id, t, wrote, u: u.map(count), q: [q.map(count), ...predictions[i]]
    }));
    const rows = intervals(samples);
    const lastWrite = tape.findLast(r => r.wrote)?.t;
    requireThat(lastWrite !== undefined, "Missing write");
    const changes = events(rows).map(e => ({...e, tail: e.t >= lastWrite}));
    const adjacent = windows(rows);
    all.push(...changes);
    pairs.push(...adjacent);
    triggers.push(...triggerLog(tape));
    const path = subset => byName(names, j =>
      sum(subset, e => Math.abs(j ? e.models[j - 1] : e.observed)));
    const held = changes.filter(e => e.held), tail = changes.filter(e => e.tail);
    attempts.push({id: tape[0].id, nReads: tape.length, lastWrite, held: held.length,
      heldPath: path(held), tail: tail.length, tailPath: path(tail), windows: timing(adjacent, 0)});
  }
  const held = all.filter(e => e.held);
  const turns = held.filter(e => e.turns.some(Boolean)).map(e => ({
    id: e.id, axis: e.axis, t: e.t, end: e.end, age: e.age,
    reversed: names.filter((_, j) => e.turns[j]),
    previous: e.previous, current: [e.observed, ...e.models]
  }));
  const splits = {
    all: tally(all), changed: tally(all.filter(e => !e.held)), held: tally(held),
    early: tally(held.filter(e => e.age < 100)), late: tally(held.filter(e => e.age >= 100)),
    noWrite: tally(held.filter(e => !e.wrote)), tail: tally(all.filter(e => e.tail))
  };
  const compare = subset => byName(names.slice(1), j => timing(subset, j));
  const pairsByModel = {
    all: compare(pairs), secondHeld: compare(pairs.filter(w => w.held[1])),
    bothHeld: compare(pairs.filter(w => w.held.every(Boolean)))
  };
  const cases = pairs.filter(w => !["differentNet", "small"].includes(w.labels[0]))
    .map(({id, axis, times, held, wrote, paths, labels}) =>
      ({id, axis, times, held, wrote, observed: paths[0], quiet: paths[1], timing: labels[0]}));
  return {names, splits, attempts, triggers, turns, pairsByModel, quietMaterialExactNet: cases};
}

function report() {
  const prior = require("../../artifacts/cl784_hold_coverage/results.json");
  const {source, gainFile, csv_sha256, gain_sha256} = prior;
  const csv = execFileSync("git", ["show", source]);
  const model = readFileSync(gainFile);
  const hash = data => createHash("sha256").update(data).digest("hex");
  requireThat(hash(csv) === csv_sha256 && hash(model) === gain_sha256, "Changed CL784 inputs");
  const tapes = parse(csv.toString()).filter(t => t[0].id >= 51 && t[0].id !== 56);
  requireThat(tapes.map(t => t[0].id).join() === "51,52,53,54,55,57,58", "Unexpected attempts");
  return {source, gainFile, csv_sha256, gain_sha256, step, ...analyze(tapes, JSON.parse(model).gain)};
}

module.exports = {classify, windows, timing, tally, triggerLog, analyze, report};
if (require.main === module) {
  const data = JSON.stringify(report(), null, 2).replace(/\[[-.,\d\struefals]+\]/g, a => a.replace(/\s/g, ""));
  process.stdout.write(data + "\n");
}
