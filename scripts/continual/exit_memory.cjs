"use strict";
// CL1135. Keep the direct readout and correct the pitch from previous exits.
const common=require("./common_lift.cjs");
const {check}=require("./action_identity.cjs");
const {clamp}=require("./execution_memory.cjs");
const solve=common.coupled;
let offset;
common.coupled=(surface,filters,w,history,angle,h,pitch,speed)=>{
  const adjusted=clamp(pitch+offset,-4,4);
  return {...solve(surface,filters,w,history,angle,h,adjusted,speed),adjusted,offset};
};
const player=require("./changed_ball.cjs");
function run(role,sample){
  if(role && !role.pause){
    offset=role.exitCorrection;
    check(Number.isFinite(offset) && Math.abs(offset)<=4,"Bad exit correction");
  }
  return player.run(role,sample);
}
module.exports={run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
