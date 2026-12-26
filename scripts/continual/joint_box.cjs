"use strict";
// CL1133. Condition one current pitch increment on the public reference limits.
const common=require("./common_lift.cjs");
const {lever}=require("./face_response.cjs");
const {derivative}=require("./face_policy.cjs");
const {effects}=require("./joint_moments.cjs");
const {arr,dot,minus,check}=require("./action_identity.cjs");
const {solve}=require("./desk_response.cjs");
const {step}=require("./execution_memory.cjs");
const original=common.coupled;
let origin,previous;

function bounds(origin,previous){
  const stop=Math.floor(3/step)*step;
  return previous.map((u,i)=>[Math.max(-8*step,-stop-u,origin[i]-stop-u),
                              Math.min(8*step,stop-u,origin[i]+stop-u)]);
}

function project(mu,cov,limits){
  // Each coordinate is free or fixed at one of two bounds. For the true
  // fixed set, the multiplier signs certify optimality of the conditional mean.
  for(let mask=0;mask<27;mask++){
    const side=mu.map((_,i)=>Math.floor(mask/3**i)%3);
    const fixed=[0,1,2].filter(i=>side[i]);
    const force=solve(fixed.map(i=>fixed.map(j=>cov[i][j])),
                      fixed.map(i=>limits[i][side[i]-1]-mu[i]));
    if(fixed.some((i,j)=>force[j]*(side[i]===1?1:-1)<-1e-8)) continue;
    const change=mu.map((x,i)=>x+dot(fixed.map(j=>cov[i][j]),force));
    if(change.every((x,i)=>x>=limits[i][0]-1e-9 && x<=limits[i][1]+1e-9))
      return change.map((x,i)=>side[i]?limits[i][side[i]-1]:x);
  }
  throw new Error("No feasible pitch update");
}

function covariance(filters,w,h){
  const taps=filters.map(derivative);
  const noise=[.35**2,...taps.map(()=>.016**2*taps.length)];
  const gram=noise.map((x,i)=>noise.map((_,j)=>i===j?x:0));
  const first=w.map((axis,i)=>{
    const lift=taps.map(t=>arr(axis.length+t.length-1,k=>dot(t,t.map((_,j)=>axis[k-j]??0))));
    let current;
    for(let k=0;k<h;k++){
      const x=[effects(axis,h-k)[0],...lift.map(v=>effects(v,h-k)[1]*lever[i]*.030)];
      x.forEach((a,j)=>x.forEach((b,l)=>gram[j][l]+=a*b));
      if(!k)current=x;
    }
    return current;
  });
  return first.map((x,i)=>{
    const y=solve(gram,x);
    return first.map((z,j)=>Number(i===j)-dot(y,z));
  });
}

common.coupled=(surface,filters,w,history,angle,h,pitch,speed)=>{
  const out=original(surface,filters,w,history,angle,h,pitch,speed);
  const limits=bounds(origin,previous),mu=out.change;
  const outside=mu.some((v,i)=>v<limits[i][0] || v>limits[i][1]);
  const change=outside?project(mu,covariance(filters,w,h),limits):mu;
  return {...out,change,unbounded:mu,limits};
};
const player=require("./changed_ball.cjs");
function run(role,sample){
  const out=player.run(role,sample);
  if(role && !role.pause)previous=origin=out.origin.slice(1,4);
  if(sample){
    const next=out.issued.slice(1,4);
    const limits=bounds(origin,previous);
    check(minus(next,previous).every((v,i)=>v>=limits[i][0] && v<=limits[i][1]),"Unexpected limit");
    previous=next;
  }
  return out;
}
module.exports={run,project,covariance,bounds};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
