"use strict";
// CL1094. Only the scope of across-drop optical memory varies.
const first=require("./first_flight.cjs");
const {check}=require("./action_identity.cjs");
const {clamp}=require("./execution_memory.cjs");
const gravity=-require("../../artifacts/cl666_motion_frame/results.json").symmetric[0][3];
let lessons,ratio,recorded;
function estimate(effect,now,law){
  if(!effect.last || effect.count || effect.open)return;
  const {time,incoming}=effect.last;
  const rise=-law*incoming,next=time+2*rise/gravity;
  if(!(rise>.25 && next>now && next-now<14/30))return;
  const frame=(Math.sqrt(2*gravity*.16)-rise)/2;
  return {at:now,index:Math.round(30*time),rise,time:next,ratio:law,
          effort:clamp(frame+effect.slope()*(-rise-frame),-.45,.45)};
}
first.opening=(effect,now)=>{
  const cue=estimate(effect,now,ratio);
  if(cue)effect.open=cue;
};
const {step}=require("./unbroken_response.cjs");
function run(role,sample){
  if(role?.commands?.length)lessons=[];
  if(role && !role.pause){
    check(["carry","once","static"].includes(role.law),"Unknown memory condition");
    ratio=!lessons.length || role.law==="static"?.8:
      role.law==="once"?lessons[0]:lessons.reduce((a,b)=>a+b)/lessons.length;
    recorded=false;
  }
  const out=step(role,sample);
  if(!recorded && out.effect?.ratio!=null){
    check(Number.isFinite(out.effect.ratio),"Nonfinite lesson");
    lessons.push(out.effect.ratio);
    recorded=true;
  }
  return out;
}
module.exports={estimate,run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
