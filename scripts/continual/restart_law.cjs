"use strict";
// CL1126. A restored lesson has the same influence as one new observation.
const {check}=require("./action_identity.cjs");
const first=require("./first_flight.cjs");
const {clamp}=require("./execution_memory.cjs");
const gravity=-require("../../artifacts/cl666_motion_frame/results.json").symmetric[0][3];
let lessons,ratio,recorded;
first.opening=(effect,now)=>{
  // Same public incoming velocity and contact time as CL1094.
  if(!effect.last || effect.count || effect.open)return;
  const {time,incoming}=effect.last;
  const rise=-ratio*incoming,next=time+2*rise/gravity;
  if(!(rise>.25 && next>now && next-now<14/30))return;
  const frame=(Math.sqrt(2*gravity*.16)-rise)/2;
  effect.open={at:now,index:Math.round(30*time),rise,time:next,ratio,
               effort:clamp(frame+effect.slope()*(-rise-frame),-.45,.45)};
};
const {step}=require("./unbroken_response.cjs");
function run(role,sample){
  if(role?.commands?.length){
    check(role.restore===null || Number.isFinite(role.restore),"Missing optical prior");
    lessons=role.restore===null?[]:[role.restore];
  }
  if(role && !role.pause){
    ratio=lessons.length?lessons.reduce((a,b)=>a+b)/lessons.length:.8;
    recorded=false;
  }
  const out=step(role,sample);
  if(!recorded && out.effect?.ratio!=null){
    check(Number.isFinite(out.effect.ratio),"Invalid optical lesson");
    lessons.push(out.effect.ratio);
    recorded=true;
  }
  return out;
}
module.exports={run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
