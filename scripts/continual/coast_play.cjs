"use strict";
// CL1358. The original motor and all downstream limit checks remain in place.
require("./elbow_actuator.cjs").install();
require("./cycle_actuator.cjs").install=()=>{};
const motor=require("./lift_choice.cjs");
const {step,clamp}=require("./execution_memory.cjs");
const direct=motor.choice;
let weights,history,estimate,kernel,old;

function adjust(w,h,k,tape){
  const near=[0,0,0],later=[0,0,0];
  for(let i=0;i<3;i++)for(let j=0;j<tape.length;j++){
    near[i]+=tape[j][i]*k[i][j+1]/8;
    later[i]+=tape[j][i]*((k[i][j+2]??0)+(k[i][j+3]??0))/16;
  }
  const mean=x=>(x[0]+x[1]+x[2])/3;
  const b=Array.from({length:10},(_,i)=>Math.exp(-.5*((2*i-9-h)/2.5)**2));
  const a=[0,1,2,3].map(j=>b.reduce((s,y,i)=>s+y*w[j*10+i],0));
  return near.map((v,i)=>Math.round(a[0]*v+a[1]*later[i]+a[2]*mean(near)+a[3]*mean(later)));
}
motor.choice=function(fit,h,ratio,speed,body,origin,u,v){
  kernel??=estimate;
  const delta=adjust(weights,h,kernel,history);
  const {alpha,d}=direct(fit,h,ratio,speed,body,origin,u,v);
  return {alpha,d:d.map((z,i)=>clamp(z+delta[i],Math.max(-8,v[i]-7),Math.min(8,v[i]+7)))};
};
const player=require("./changing_arm.cjs");
function run(role,sample){
  if(role?.commands?.length){
    weights=role.residual;
    if(weights.length!==40||!weights.every(Number.isFinite))throw Error("Invalid residual");
  }
  if(sample){
    estimate=sample.kernel;
    if(estimate.length!==3||estimate.some(v=>v.length!==8||!v.every(Number.isFinite)))
      throw Error("Invalid response");
  }
  const out=player.run(role,sample);
  if(role&&!role.pause){
    old=out.origin.slice(1,4);
    history=[];
    kernel=null;
  }
  if(sample){
    const now=out.issued.slice(1,4);
    if(kernel){
      history.unshift(now.map((v,i)=>(v-old[i])/step));
      if(history.length>7)history.pop();
    }
    old=now;
  }
  return out;
}
module.exports={adjust,run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
