"use strict";
// CL784. All scoring operates on integer encoder counts, outside the simulator.
const {execFileSync} = require("node:child_process");
const {createHash} = require("node:crypto");
const {readFileSync} = require("node:fs");
const {AXES, parse, requireThat} = require("./desk_response.cjs");

const source = "aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91:artifacts/real_bouncing/desk65/readings.csv";
const gainFile = "artifacts/cl696_desk_response/results.json";
const step = 360/4096;
const count = x => Math.round(x/step);
const material = x => Math.abs(x) >= 2;
const names = ["quiet","single+","single-","repeat+","repeat-"];
const variants = names.concat(names.map(s => "swap/"+s));
const groups = {quiet:1, native:5, both:10};

// Importing the historical disturbance reads a pinned public git object.
// Keep that dependency local so tests can score arbitrary traces without it.
function replay(tape, gain, swapped) {
  const {Plant} = require("./lag_probe.cjs");
  const {Residual} = require("./recorded_motion.cjs");
  const {Recurring} = require("./repeat_settling.cjs");
  const plant = new Plant(gain, "curve", swapped);
  const offsets = [new Residual(0), new Residual(1), new Residual(-1),
    new Recurring(1), new Recurring(-1)];
  return tape.map((row,i) => {
    const target = row.u.map(x => count(x)*step);
    const q = offsets.map(effect => {
      const delta = effect.at(i);
      effect.observe(i, target[0]);
      return plant.q.map((angle,a) => count(angle + delta[a+1]*(180/Math.PI)));
    });
    plant.advance(target);
    return q;
  });
}

// A sample contains that read's three commanded counts and a list of measured
// triples (recorded first, then each model), prior to issuing those commands.
function intervals(samples) {
  const out = [];
  let change = 0;
  for (let i=0; i+1<samples.length; ++i) {
    const {id,t,wrote,u,q} = samples[i], next = samples[i+1];
    requireThat(next.id===id && next.t>t && q.length===next.q.length, "Trace boundary");
    if (i===0 || u.some((x,a) => x!==samples[i-1].u[a])) change = i;
    const age = +(t-samples[change].t).toFixed(3);
    const d = q.map((angles,m) => angles.map((x,a) => next.q[m][a]-x));
    out.push({id,t,end:next.t,wrote,u,d,age,held:change!==i});
  }
  return out;
}

function events(rows) {
  if (!rows.length) return [];
  const out = [];
  for (const [a,axis] of AXES.entries()) {
    // A reversal requires both material steps in a single model and hold.
    const prior = Array(rows[0].d.length).fill(0);
    for (const [i,row] of rows.entries()) {
      const {id,t,end,wrote,u,d,age,held} = row;
      const steps = d.map(x => x[a]);
      const turns = steps.map((x,m) => {
        if (!held) prior[m] = 0;
        if (!held || !material(x)) return false;
        const turn = x*prior[m]<0;
        prior[m] = x;
        return turn;
      });
      const priorRow = held && rows[i-1]?.held ? rows[i-1] : null;
      const adjacent = [priorRow, held && rows[i+1]?.held ? rows[i+1] : null].filter(Boolean);
      const [observed,...models] = steps;
      const nearby = adjacent.map(r => r.d.slice(1).map(x => x[a]));
      const hidden = material(observed) && adjacent.some(r => Math.abs(observed+r.d[0][a])<=1);
      const previous = priorRow ? priorRow.d.map(x => x[a]) : null;
      out.push({id,t,end,axis,age,held,wrote,u,observed,models,previous,nearby,turns,hidden});
    }
  }
  return out;
}

function compare(e, size) {
  const moves = e.models.slice(0,size), magnitude = Math.abs(e.observed);
  const max = Math.max(...moves.map(Math.abs));
  const same = x => material(x) && x*e.observed>0;
  const seen = material(e.observed);
  const miss = seen && !material(max);
  const withNeighbors = moves.concat(...e.nearby.map(r => r.slice(0,size)));
  return {
    seen, miss, large:miss && magnitude>=3,
    wrong:seen && !moves.some(same),
    falseAlarm:!seen && material(max),
    excess:Math.max(0,magnitude-max),
    stillQuiet:miss && !withNeighbors.some(material),
    stillWrong:seen && !withNeighbors.some(same),
    turn:e.turns[0],
    turnMiss:e.turns[0] && !moves.some((x,m) => same(x) && e.turns[m+1]),
    hidden:e.hidden
  };
}

function tally(events, size) {
  const rows = events.map(e => compare(e,size));
  const total = key => rows.filter(r => r[key]).length;
  const ids = key => [...new Set(events.filter((_,i) => rows[i][key]).map(e => e.id))];
  return {n:rows.length, attempts:[...new Set(events.map(e => e.id))],
    seen:total("seen"), seenIds:ids("seen"), miss:total("miss"), missIds:ids("miss"),
    large:total("large"), wrong:total("wrong"), falseAlarm:total("falseAlarm"),
    excess:Math.max(0,...rows.map(x => x.excess)),
    beyondMax:rows.filter(r => r.seen && r.excess>0).length,
    ...(events.every(e => e.held) ? {
      stillQuiet:total("stillQuiet"), stillWrong:total("stillWrong"),
      turns:total("turn"), turnMiss:total("turnMiss"), hidden:total("hidden")
    } : {})};
}

function analyze(tapes,gain) {
  const records = tapes.flatMap(tape => {
    const native = replay(tape,gain,false), swap = replay(tape,gain,true);
    return events(intervals(tape.map(({id,t,wrote,u,q},i) =>
      ({id,t,wrote,u:u.map(count),q:[q.map(count),...native[i],...swap[i]]}))));
  });
  const held = records.filter(e => e.held);
  const summary = subset => Object.fromEntries(Object.entries(groups).map(([name,n]) =>
    [name,tally(subset,n)]));
  return {
    ids:tapes.map(t => t[0].id),
    held:summary(held), changed:summary(records.filter(e => !e.held)),
    early:tally(held.filter(e => e.age<100),10),
    late:tally(held.filter(e => e.age>=100),10),
    noWrite:tally(held.filter(e => !e.wrote),10),
    heldAxes:Object.fromEntries(AXES.map(a => [a,tally(held.filter(e => e.axis===a),10)])),
    // Keep every material observation under a hold, including the source trace.
    details:held.filter(e => material(e.observed)).map(e => ({
      id:e.id,axis:e.axis,t:e.t,end:e.end,age:e.age,wrote:e.wrote,u:e.u,
      observed:e.observed,models:e.models,previous:e.previous,all:compare(e,10)
    }))
  };
}

function report() {
  const csv = execFileSync("git",["show",source],{encoding:"utf8"});
  const raw = readFileSync(gainFile);
  const hash = data => createHash("sha256").update(data).digest("hex");
  const tapes = parse(csv);
  requireThat(tapes.length===18 && tapes.every((t,i) => t[0].id===41+i), "Wrong public history");
  const {gain} = JSON.parse(raw);
  const select = f => analyze(tapes.filter(t => f(t[0].id)), gain);
  return {source,csv_sha256:hash(csv),gainFile,gain_sha256:hash(raw),step,variants,
    primary:select(id => id>=51 && id!==56), waveSource:select(id => id===56),
    curveFit:select(id => id<=50)};
}

module.exports = {intervals,events,compare,tally,replay,report};
if (require.main===module) {
  // Keep numeric sequences (e.g. the ten increments) on one line each.
  const json = JSON.stringify(report(),null,2).replace(/\[[-.,\d\s]+\]/g, v => v.replace(/\s/g,""));
  process.stdout.write(json+"\n");
}
