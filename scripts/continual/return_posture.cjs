"use strict";
// CL1093. Preserve upward travel in the issued commands, independently
// of current measured angles. A past optical event supplies the label.
const common=require("./common_lift.cjs");
const {lever}=require("./face_response.cjs");
const {effects}=require("./joint_moments.cjs");
const {pending,derivative}=require("./face_policy.cjs");
const {dot,arr,minus,check}=require("./action_identity.cjs");
const {solve}=require("./desk_response.cjs");
const {step,clamp}=require("./execution_memory.cjs");

function read(surface,filters,w,history,angle,h,pitch,speed,issued,goal){
  const taps=filters.map(derivative);
  const obs=[angle.reduce((a,b)=>a+b),...taps.map(t=>pending(surface,t,w,history,h)),issued];
  const targets=[pitch,...taps.map(()=>speed),goal];
  const noise=[.35**2,...taps.map(()=>.016**2*taps.length),(8*step)**2];
  const cov=noise.map((x,i)=>noise.map((_,j)=>i===j?x:0));
  const first=w.map((axis,i)=>{
    history[i].forEach((du,k)=>{
      obs[0]+=du*(effects(axis,h+k+1)[0]-effects(axis,k+1)[0]);
    });
    const lift=taps.map(t=>arr(axis.length+t.length-1,k=>dot(t,t.map((_,j)=>axis[k-j]??0))));
    let current;
    for(let k=0;k<h;k++){
      const x=[effects(axis,h-k)[0],...lift.map(v=>effects(v,h-k)[1]*lever[i]*.030),1];
      x.forEach((a,j)=>x.forEach((b,l)=>cov[j][l]+=a*b));
      if(!k)current=x;
    }
    return current;
  });
  const coeff=solve(cov,minus(targets,obs));
  return {pending:obs,change:first.map(x=>dot(x,coeff)),goal};
}
const sum=u=>u[1]+u[2]+u[3];
function bias(errors){
  return clamp(errors.reduce((a,b)=>a+b,0)/(errors.length+1),-24*step,24*step);
}
let goal,offset,trace,errors,learned;
common.coupled=(...args)=>read(...args,trace.at(-1)??0,goal);
const player=require("./early_request.cjs");
function run(role,sample){
  if(role?.commands?.length)errors=[];
  const out=player.run(role,sample);
  if(role && !role.pause){
    check(["correct","neutral"].includes(role.repeat),"Unknown endpoint");
    trace=[]; learned=false; offset=sum(out.origin);
    goal=role.repeat==="correct"?bias(errors):0;
  }else if(!role){
    const e=out.effect;
    if(!learned && e?.n===2 && e.label){
      const actual=trace[e.label.index-1];
      check(Number.isFinite(actual),"Missing historical command");
      errors.push(goal-actual);
      learned=true;
    }
    trace.push(sum(out.issued)-offset);
  }
  return out;
}
module.exports={bias,read,run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
