"use strict";
// CL1088. Condition a joint increment with off-diagonal prior moments.
const common=require("./common_lift.cjs");
const {lever}=require("./face_response.cjs");
const {effects}=require("./joint_moments.cjs");
const {pending,derivative}=require("./face_policy.cjs");
const {dot,arr,minus,check}=require("./action_identity.cjs");
const {solve}=require("./desk_response.cjs");

function read(surface,filters,w,history,angle,h,pitch,speed,C){
  check(h>0 && C.length===3 && filters.length,"Missing readout");
  const taps=filters.map(derivative);
  const obs=[angle.reduce((a,b)=>a+b),...taps.map(t=>pending(surface,t,w,history,h))];
  const target=[pitch,...taps.map(()=>speed)];
  const cov=target.map((_,a)=>target.map((_,b)=>a!==b?0:a?.016**2*taps.length:.35**2));
  const lift=w.map((axis,i)=>{
    history[i].forEach((du,k)=>{
      obs[0]+=du*(effects(axis,h+k+1)[0]-effects(axis,k+1)[0]);
    });
    return taps.map(t=>arr(axis.length+t.length-1,k=>dot(t,t.map((_,j)=>axis[k-j]??0))));
  });
  let first;
  for(let k=0;k<h;k++){
    const rows=w.map((axis,i)=>[effects(axis,h-k)[0],
      ...lift[i].map(v=>effects(v,h-k)[1]*lever[i]*.030)]);
    const weighted=C.map(c=>target.map((_,j)=>dot(c,rows.map(r=>r[j]))));
    rows.forEach((row,i)=>row.forEach((a,j)=>weighted[i].forEach((b,l)=>cov[j][l]+=a*b)));
    if(!k)first=weighted;
  }
  const coeff=solve(cov,minus(target,obs));
  return {pending:obs,change:first.map(x=>dot(x,coeff)),correlation:C};
}
let matrix;
common.coupled=(...args)=>read(...args,matrix);
const prior=require("./early_request.cjs");
function run(role,sample){
  if(role && !role.pause)matrix=role.coordination;
  return prior.run(role,sample);
}
module.exports={read,run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
