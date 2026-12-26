"use strict";
// CL1119. Select leveling from the forecast at activation.
const common=require("./common_lift.cjs");
const {clamp}=require("./execution_memory.cjs");
const original=common.coupled;
let remaining,offset;
function correction(angle,spot){
  return Number.isFinite(spot) && Math.sign(angle)*spot>1?angle:0;
}
common.coupled=(surface,filters,w,history,angle,h,pitch,speed)=>{
  const corrected=clamp(pitch-offset,-4,4);
  return {...original(surface,filters,w,history,angle,h,corrected,speed),corrected,offset};
};
const player=require("./one_setup.cjs");
function run(role,sample){
  if(sample)offset=correction(remaining,sample.spot);
  const out=player.run(role,sample);
  if(role && !role.pause){
    const u=out.origin;
    remaining=role.estimate+u[1]+u[2]+u[3];
    offset=0;
  }
  return out;
}
module.exports={run,correction};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
