"use strict";
// CL950. Environment only. Isolated public motor receipts with no rollouts
// or private settings supplied to the Python predictor.
const {readFileSync}=require("node:fs");
const {Plant}=require("./lag_probe.cjs");
const {limitWrite}=require("./execution_memory.cjs");
const gain=require("../../artifacts/cl696_desk_response/results.json").gain;

function replay(commands,body) {
  const plant=new Plant(gain,body===2||body===3?"limited":"curve",!!(body%2));
  if(body>=4) plant.response=plant.response.map(r=>[0,...r]);
  const q=[[0,0,0]],u=[];
  let previous=q[0];
  for(const target of commands) {
    previous=limitWrite(target,previous);
    u.push(previous);
    q.push(plant.advance(previous));
  }
  return {q,u};
}
module.exports={replay};
if(require.main===module) {
  const batches=JSON.parse(readFileSync(0,"utf8"));
  process.stdout.write(JSON.stringify(Array.from({length:6},(_,body)=>
    batches.map(seq=>replay(seq,body)))));
}
