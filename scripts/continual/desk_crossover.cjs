"use strict";
// CL1058. Only the replay fixture sees the actuator order.
const {readFileSync} = require("node:fs");
const assert = require("node:assert/strict");
const {Plant} = require("./lag_probe.cjs");
const {limitWrite} = require("./execution_memory.cjs");
const {replay} = require("./response_population.cjs");
const {gain} = require("../../artifacts/cl696_desk_response/results.json");

function capture(commands, swapped) {
  const arm = new Plant(gain,"curve",swapped);
  let q = [0,0,0], last = q;
  const reads = commands.map(u=>{
    assert.deepEqual(limitWrite(u,last),u);
    const row = {q,u};
    q = arm.advance(u);
    last = u;
    return row;
  });
  return [...reads,{q,u:last}];
}

function experiment({checks,sources,targets}) {
  for (const {u,q,swap} of checks) {
    const trace = capture(u,swap);
    // Treat signed encoder zero as the same reading.
    assert.deepEqual(trace.slice(0,-1).map(t=>t.q.map(x=>x+0)),q);
  }
  const memories = {};
  const orders = [false,true];
  for (const [skill,rows] of Object.entries(sources)) {
    memories[skill] = orders.map(swap=>rows.map(u=>replay(capture(u,swap),"carry").memory));
  }
  const results = targets.map(u=>orders.map((swap,k)=>{
    const rows = capture(u,swap);
    const run = (role,prior)=>replay(rows,role,prior).predictions.slice(1);
    const predictions = {reset:[run("reset")]};
    for (const [skill,bank] of Object.entries(memories)) {
      predictions[skill] = bank[k].map(p=>run("carry",p));
      predictions[skill+"_other"] = bank[1-k].map(p=>run("carry",p));
    }
    for (const role of ["fixed","rotate"]) {
      predictions[role] = memories.bounce[k].map(p=>run(role,p));
    }
    return {q:rows.map(t=>t.q),predictions};
  }));
  return {results,files:Object.keys(require.cache),node:process.version};
}

module.exports={capture,experiment};
if (require.main===module) {
  process.stdout.write(JSON.stringify(experiment(JSON.parse(readFileSync(0,"utf8")))));
}
