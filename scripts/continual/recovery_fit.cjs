"use strict";
// CL1446. Alternative direct increment learned with motion costs in CL1438.
const {serve}=require("./renew_motion.cjs");
const {clamp}=require("./execution_memory.cjs");
const w=require("../../artifacts/cl1438_renew_lift/fit.json").w;
function practiced({h,p},ratio,speed,body,u,v){
  const x=Array.from({length:7},(_,j)=>Math.exp(-.5*((h/p+.25-j*1.25/6)/.17)**2));
  const f=k=>x.reduce((s,y,j)=>s+y*w[k+j],0);
  const z=f(0)+(p-8)/3*f(7),gain=f(14),mean=(u[0]+u[1]+u[2])/3;
  return u.map((s,i)=>{
    const y=z+gain*clamp((body[i]-.45)/.32,-1.5,1.5)+w[21]*mean/18+w[22]*(s-mean)/12+w[23]*v[i]/8;
    return clamp(Math.round(y),Math.max(-8,v[i]-4),Math.min(8,v[i]+4));
  });
}
module.exports={practiced};
if(require.main===module)serve(practiced);
