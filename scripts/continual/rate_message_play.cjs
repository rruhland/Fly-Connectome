"use strict";
// CL1814. Add the learned experience term before the existing joint limiters.
const actor=require("./landing_play.cjs");
const base=require("./rate_feedback.cjs");
const {clamp}=require("./execution_memory.cjs");
const original=base.rates;
let rate=null,residual=null;
base.rates=function(h,...args){
  const step=original(h,...args);
  if(!rate)return step;
  const w=rate.map((_,j)=>Math.exp(-.5*((h-8+3*j)/1.65)**2));
  const delta=w.reduce((s,v,j)=>s+v*rate[j],0)/Math.max(1,w.reduce((a,b)=>a+b,0));
  residual=clamp(delta,-7,7);
  return {...step,raw:step.raw.map(x=>x+residual)};
};
function run(role,sample){
  if(role&&!role.pause)rate=null;
  if(sample?.fromReady){
    rate=sample.fromReady.cell.shift;
    if(rate.length!==8||!rate.every(Number.isFinite))throw Error("Malformed update");
  }
  residual=null;
  const out=actor.run(role,sample);
  if(residual===null)return out;
  if(!out.driveChange)throw Error("Missing base rate");
  return {...out,driveChange:out.driveChange.map(x=>x+residual),rateChange:residual};
}
module.exports={run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
