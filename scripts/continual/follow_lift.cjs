"use strict";
// CL1121. Condition a single current joint change on two velocity observations.
const common=require("./common_lift.cjs");
const {lever}=require("./face_response.cjs");
const {pending,derivative}=require("./face_policy.cjs");
const {effects}=require("./joint_moments.cjs");
const {arr,dot,minus,check}=require("./action_identity.cjs");
const {solve}=require("./desk_response.cjs");
const gravity=-require("../../artifacts/cl666_motion_frame/results.json").symmetric[0][3];
const period=60*Math.sqrt(2*.045/gravity);
let tool;

function follow(surface,filters,w,history,angle,h,pitch,speed){
  const taps=[...filters,tool].map(derivative);
  const times=[...filters.map(()=>h),h+period];
  const long=Object.create(surface);
  long.changes=j=>arr(tool.length,i=>surface.at(j-i)-surface.at(j-i-1));
  const obs=[angle.reduce((a,b)=>a+b),...taps.map((t,i)=>pending(long,t,w,history,times[i]))];
  const noise=[.35**2,...filters.map(()=>.016**2*filters.length),.016**2];
  const gram=noise.map((x,i)=>noise.map((_,j)=>i===j?x:0));
  const first=w.map((axis,i)=>{
    history[i].forEach((du,k)=>{
      obs[0]+=du*(effects(axis,h+k+1)[0]-effects(axis,k+1)[0]);
    });
    const lift=taps.map(t=>arr(axis.length+t.length-1,k=>dot(t,t.map((_,j)=>axis[k-j]??0))));
    let current;
    for(let k=0;k<h+period;k++){
      const x=[effects(axis,h-k)[0],...lift.map((v,j)=>effects(v,times[j]-k)[1]*lever[i]*.030)];
      x.forEach((a,j)=>x.forEach((b,l)=>gram[j][l]+=a*b));
      if(!k)current=x;
    }
    return current;
  });
  const coeff=solve(gram,minus([pitch,...taps.map(()=>speed)],obs));
  return {pending:obs,change:first.map(x=>dot(x,coeff)),period};
}
common.coupled=follow;
const player=require("./one_setup.cjs");
function run(role,sample){
  if(role && !role.pause){
    tool=role.following;
    check(tool.length===30 && tool.every(Number.isFinite),"Missing Ready response");
  }
  return player.run(role,sample);
}
module.exports={run,period};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
