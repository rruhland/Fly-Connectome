"use strict";
// CL1019. Support function of the rate box intersected with one
// pitch constraint. No planned action sequence or simulated state.
const {listenReadout}=require("./second_deadline.cjs");
const {derivative}=require("./face_policy.cjs");
const {effects}=require("./joint_moments.cjs");
const {step,clamp}=require("./execution_memory.cjs");
const {arr,check,dot}=require("./action_identity.cjs");
const {lever}=require("./face_response.cjs");

const sum=a=>a.reduce((x,y)=>x+y,0), mean=a=>sum(a)/a.length;
const limit=8*step;
function ceiling(filters,w,h,pitch,pending,both) {
  const taps=filters.map(derivative);
  const rows=[];
  w.forEach((joint,i)=>{
    const lift=taps.map(t=>arr(joint.length+t.length-1,k=>dot(t,t.map((_,j)=>joint[k-j]??0))));
    for(let k=0;k<h;k++) {
      const a=effects(joint,h-k)[0];
      const b=mean(lift.map(v=>effects(v,h-k)[1]))*lever[i]*.030;
      rows.push([a,b]);
    }
  });
  // min_z z*delta + L sum |b-z*a|. The optimum is a weighted
  // quantile of b/a. Project infeasible pitch onto its nearest endpoint.
  const mass=sum(rows.map(([a])=>Math.abs(a)));
  const delta=clamp(pitch-pending[0],-limit*mass,limit*mass);
  let z=0;
  if(both && mass>0) {
    const ranked=rows.filter(([a])=>a!==0).map(([a,b])=>[b/a,Math.abs(a)]).sort((a,b)=>a[0]-b[0]);
    let left=(mass-delta/limit)/2;
    for(const [value,weight] of ranked) {
      z=value;
      left-=weight;
      if(left<=1e-10) break;
    }
  }
  return mean(pending.slice(1))+z*delta+limit*sum(rows.map(([a,b])=>Math.abs(b-z*a)));
}
module.exports={ceiling};
if(require.main===module) listenReadout(({control,treatment},original,args)=>{
  check(["broad","speed"].includes(treatment),"Unknown speed readout");
  const e=control.effect;
  const result=original(...args);
  if(e.count<2 && !e.cue) return result;
  const [,filters,w,,,h,pitch,target]=args;
  const cap=ceiling(filters,w,h,pitch,result.pending,treatment==="broad");
  const requested=Math.min(target,Math.max(0,cap));
  const sent=requested===target?result:original(...args.slice(0,-1),requested);
  return {...sent,cap,requested};
});
