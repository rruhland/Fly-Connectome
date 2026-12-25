"use strict";
// CL1020. Project only the present action against a predicted loss of lift.
const {listenReadout}=require("./second_deadline.cjs");
const {derivative}=require("./face_policy.cjs");
const {effects}=require("./joint_moments.cjs");
const {step,clamp}=require("./execution_memory.cjs");
const {arr,check,dot}=require("./action_identity.cjs");
const {lever}=require("./face_response.cjs");
const {Response}=require("./impact_receipt.cjs");
const prior=new Response("frozen").slope(), limit=8*step;
const mean=a=>a.reduce((x,y)=>x+y,0)/a.length;
const clip=v=>clamp(v,-limit,limit);

function preserve(change,b,need) {
  const start=change.map(clip);
  const gap=need-dot(start,b);
  if(gap<=0) return change;
  // KKT multiplier of the one-sided quadratic speed residual.
  const projected=x=>start.map((v,j)=>clip(v+x*b[j]));
  let lo=0,hi=gap/.016**2;
  for(let i=0;i<44;i++) {
    const x=(lo+hi)*.5;
    if(dot(projected(x),b)+.016**2*x<need) lo=x;
    else hi=x;
  }
  return projected(hi);
}

function room(filters,w,h,pending) {
  const taps=filters.map(derivative);
  const avg=taps[0].map((_,i)=>mean(taps.map(t=>t[i])));
  let left=mean(pending.slice(1));
  const b=w.map((joint,i)=>{
    const lift=arr(joint.length+avg.length-1,k=>dot(avg,avg.map((_,j)=>joint[k-j]??0)));
    const gain=t=>effects(lift,t)[1]*lever[i]*.030;
    for(let k=1;k<h;k++) left+=limit*Math.abs(gain(h-k));
    return gain(h);
  });
  return {left,b};
}
module.exports={preserve,room};
if(require.main===module) listenReadout(({control,treatment},original,args)=>{
  check(["broad","prior"].includes(treatment),"Unknown comparison");
  const e=control.effect;
  const base=original(...args);
  if(e.count<2 && !e.cue) return base;
  const [,filters,w,,,h,,demand]=args;
  const slope=treatment==="prior"?prior:e.slope();
  const sustain=clamp(-slope*(e.cue?.rise??-e.last.incoming),0,Math.max(0,demand));
  const {left,b}=room(filters,w,h,base.pending);
  return {...base,left,b,sustain,raw:base.change,change:preserve(base.change,b,sustain-left)};
});
