"use strict";
// CL1091. Learn an interval, without prescribing a motion at that interval.
const common=require("./common_lift.cjs");
const {lever}=require("./face_response.cjs");
const {effects}=require("./joint_moments.cjs");
const {pending,derivative}=require("./face_policy.cjs");
const {dot,arr,minus,check}=require("./action_identity.cjs");
const {solve}=require("./desk_response.cjs");
const gravity=-require("../../artifacts/cl666_motion_frame/results.json").symmetric[0][3];
const initial=60*Math.sqrt(.32/gravity);

function read(surface,filters,w,history,angle,h,pitch,speed,period){
  check(h>0 && period>0 && filters.length,"Missing readout");
  const taps=filters.map(derivative);
  const obs=[angle.reduce((a,b)=>a+b),...taps.map(t=>pending(surface,t,w,history,h))];
  const target=[pitch,...taps.map(()=>speed)];
  const cov=target.map((_,a)=>target.map((_,b)=>a!==b?0:a?.016**2*taps.length:.35**2));
  function accumulate(v,weight){
    v.forEach((a,j)=>v.forEach((b,l)=>cov[j][l]+=weight*a*b));
  }
  const first=w.map((axis,i)=>{
    history[i].forEach((du,k)=>{
      obs[0]+=du*(effects(axis,h+k+1)[0]-effects(axis,k+1)[0]);
    });
    const lift=taps.map(t=>arr(axis.length+t.length-1,k=>dot(t,t.map((_,j)=>axis[k-j]??0))));
    const cosine=target.map(()=>0),sine=target.map(()=>0);
    let now;
    for(let k=0;k<h;k++){
      const x=[effects(axis,h-k)[0],...lift.map(v=>effects(v,h-k)[1]*lever[i]*.030)];
      if(!k)now=x;
      const theta=2*Math.PI*k/period;
      x.forEach((a,j)=>{
        cosine[j]+=Math.cos(theta)*a;
        sine[j]+=Math.sin(theta)*a;
      });
      accumulate(x,.15);
    }
    accumulate(cosine,.85);
    accumulate(sine,.85);
    return now.map((v,j)=>.15*v+.85*cosine[j]);
  });
  const coeff=solve(cov,minus(target,obs));
  return {pending:obs,change:first.map(x=>dot(x,coeff)),period};
}

let lessons,period,taken;
common.coupled=(...args)=>read(...args,period);
const prior=require("./early_request.cjs");
function run(role,sample){
  if(role?.commands?.length)lessons=[];
  if(role && !role.pause){
    check(["adapt","fixed"].includes(role.repeat),"Unknown period");
    period=role.repeat==="adapt" && lessons.length?lessons.reduce((a,b)=>a+b)/lessons.length:initial;
    taken=false;
  }
  const out=prior.run(role,sample);
  if(!taken && out.effect?.label && out.effect.n===1){
    const v=out.effect.label.outgoing;
    check(v>0,"Nonpositive rebound label");
    lessons.push(60*v/gravity);
    taken=true;
  }
  return out;
}
module.exports={initial,read,run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
