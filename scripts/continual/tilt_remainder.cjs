"use strict";
// CL1098. Carry the unachieved part of visual alignment into the readout.
const common=require("./common_lift.cjs");
const {clamp,step}=require("./execution_memory.cjs");
const {check}=require("./action_identity.cjs");
const original=common.coupled;
let offset;
function remainder(mode,estimate,origin){
  const u=origin[1]+origin[2]+origin[3];
  check(["residual","generic_tilt"].includes(mode),"Unknown correction");
  if(mode==="generic_tilt")return Math.abs(estimate)>33*step?Math.sign(estimate)*2.5:0;
  return estimate+u;
}
common.coupled=(surface,filters,w,history,angle,h,pitch,speed)=>{
  const corrected=clamp(pitch-offset,-4,4);
  return {...original(surface,filters,w,history,angle,h,corrected,speed),corrected,offset};
};
const player=require("./one_setup.cjs");
function run(role,sample){
  const out=player.run(role,sample);
  if(role && !role.pause)offset=remainder(role.modeTilt,role.estimate,out.origin);
  return out;
}
module.exports={run,remainder};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
