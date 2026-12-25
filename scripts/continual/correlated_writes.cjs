"use strict";
// CL1078. Read one bounded action from correlated joint increments.
const common=require("./common_lift.cjs");
const {lever}=require("./face_response.cjs");
const {effects}=require("./joint_moments.cjs");
const {pending,derivative}=require("./face_policy.cjs");
const {dot,arr,minus,check}=require("./action_identity.cjs");
const {solve}=require("./desk_response.cjs");

function read(surface,filters,w,history,angle,h,pitch,speed,rho) {
  check(h>0 && rho>=0 && rho<1 && filters.length,"Invalid rate memory");
  const taps=filters.map(derivative);
  const input=Object.create(surface);
  const n=Math.max(...filters.map(v=>v.length));
  input.changes=j=>arr(n,i=>surface.at(j-i)-surface.at(j-i-1));
  const observed=[angle.reduce((a,b)=>a+b),...taps.map(t=>pending(input,t,w,history,h))];
  const targets=[pitch,...taps.map(()=>speed)];
  const cov=targets.map((_,a)=>targets.map((_,b)=>a!==b?0:a?.016**2*taps.length:.35**2));
  // Each new rate innovation has variance 1-rho^2. Its influence on
  // subsequent exchanges decays by rho. Marginalize all later innovations.
  const variance=1-rho*rho;
  const first=w.map((axis,i)=>{
    const lift=taps.map(t=>arr(axis.length+t.length-1,k=>
      dot(t,t.map((_,j)=>axis[k-j]??0))));
    history[i].forEach((du,k)=>{
      observed[0]+=du*(effects(axis,h+k+1)[0]-effects(axis,k+1)[0]);
    });
    let x=targets.map(()=>0);
    for(let k=Math.ceil(h)-1;k>=0;k--){
      const gain=[effects(axis,h-k)[0],...lift.map(a=>effects(a,h-k)[1]*lever[i]*.030)];
      x=gain.map((v,j)=>v+rho*x[j]);
      x.forEach((a,j)=>x.forEach((b,l)=>cov[j][l]+=variance*a*b));
    }
    x.forEach((v,j)=>observed[j]+=rho*history[i][0]*v);
    return x;
  });
  const coeff=solve(cov,minus(targets,observed));
  const change=first.map((v,i)=>rho*history[i][0]+variance*dot(v,coeff));
  return {pending:observed,change,rho};
}

let memory;
common.coupled=(surface,filters,...args)=>{
  check(memory && [0,.65].includes(memory.rho),"Missing conditioned response");
  return read(surface,memory.kernel?[memory.kernel]:filters,...args,memory.rho);
};
const {step}=require("./unbroken_response.cjs");
function run(role,sample){
  if(role?.pause) memory=null;
  if(role && !role.pause) memory=role.rate;
  return step(role,sample);
}
module.exports={read,run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
