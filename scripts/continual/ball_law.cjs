"use strict";
// CL1083. Store a public response estimate only after it becomes available.
const first=require("./first_flight.cjs");
const {check}=require("./action_identity.cjs");
const {clamp}=require("./execution_memory.cjs");
const gravity=-require("../../artifacts/cl666_motion_frame/results.json").symmetric[0][3];
const original=first.opening;
let mode,samples,ratio,recorded;
function prior(method,rows){
  if(method==="constant")return .57;
  check(["mean","last"].includes(method),"Missing law memory");
  if(!rows.length)return .8;
  return method==="last"?rows.at(-1):rows.reduce((a,b)=>a+b,0)/rows.length;
}
first.opening=(effect,now)=>{
  if(effect.open)return;
  original(effect,now);
  if(!effect.open || ratio===.8)return;
  const cue=effect.open;
  const speed=(effect.history[cue.index+1]-effect.history[cue.index-1])*15;
  const rise=speed+ratio*(speed-effect.last.incoming);
  const time=effect.last.time+2*rise/gravity;
  if(!(rise>.25 && time>now && time-now<14/30))return;
  const frame=(Math.sqrt(2*gravity*.16)-rise)/2;
  const effort=clamp(frame+effect.slope()*(-rise-frame),-.45,.45);
  effect.open={...cue,rise,time,effort,ratio,original:cue};
};
const {step}=require("./unbroken_response.cjs");
function run(role,sample){
  if(role?.commands?.length)samples=[];
  if(role && !role.pause){
    mode=role.law;
    ratio=prior(mode,samples);
    recorded=false;
  }
  const out=step(role,sample);
  if(!recorded && out.effect?.ratio!=null){
    check(Number.isFinite(out.effect.ratio),"Nonfinite lesson");
    samples.push(out.effect.ratio);
    recorded=true;
  }
  return out;
}
module.exports={prior,run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
