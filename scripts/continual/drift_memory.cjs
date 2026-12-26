"use strict";
// CL1117. Admit the residual leveling cost using earlier optical drift.
const common=require("./common_lift.cjs");
const {clamp}=require("./execution_memory.cjs");
const {check}=require("./action_identity.cjs");
const original=common.coupled;
let offset,memory,recorded,mode;

function update(mode,old,v){
  check(["drift","first"].includes(mode) && Number.isFinite(v),"Invalid drift update");
  if(old===null)return v;
  return mode==="first"?old:(old+v)/2;
}
function correction(remaining,v){
  return v!==null && Math.sign(remaining)*v*.25>.040?remaining:0;
}
common.coupled=(surface,filters,w,history,angle,h,pitch,speed)=>{
  const corrected=clamp(pitch-offset,-4,4);
  return {...original(surface,filters,w,history,angle,h,corrected,speed),corrected,offset};
};
const player=require("./one_setup.cjs");
function run(role,sample){
  if(role?.commands?.length)memory=null;
  const out=player.run(role,sample);
  if(role && !role.pause){
    mode=role.modeTilt;
    recorded=false;
    const u=out.origin;
    offset=correction(role.estimate+u[1]+u[2]+u[3],memory);
    out.driftPrior=memory;
  }else if(out.started && !recorded && sample.drift?.early_y!=null){
    memory=update(mode,memory,sample.drift.early_y);
    recorded=true;
  }
  return out;
}
module.exports={run,correction,update};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
