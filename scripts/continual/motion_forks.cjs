"use strict";
// CL723. Mechanical diagnostic. Apply one bounded change then retain the
// previous reference stream. Never supply these counterfactuals to the actor.
const {createInterface}=require("node:readline");
const {limitWrite,step}=require("./execution_memory.cjs");
const {ready,degrees,arm,pose}=require("./delayed_contacts.cjs");
const {minus,scale,encoder,check}=require("./action_identity.cjs");
const {path}=require("./causal_impact.cjs");
const gain=require("../../artifacts/cl696_desk_response/results.json").gain;
const origin=pose(ready).slice(0,3);

function simulate({swap,targets,index,delta,stop}) {
  const motor=arm(gain,"curve",swap);
  let q=ready,last=[0,0,0,0,0];
  return targets.map((original,j)=>{
    const desired=original.map((v,a)=>v-(j===index && a>=1 && a<=3?delta*step:0));
    const u=j>=stop?last:limitWrite(desired,last);
    check(u.every((v,k)=>Math.abs(v-last[k])<=8*step+1e-10 && Math.abs(v)<=3),"Bounds");
    const after=motor(u);
    const steps=path(motor.plant,q,after).map(p=>[p.fraction,p.gravity,
      ...minus(p.pose.slice(0,3),origin),...p.pose.slice(3)]);
    const result={u,steps,read:pose(encoder(q))[2]-origin[2],actual:scale(minus(q,ready),degrees)};
    q=after;last=u;
    return result;
  });
}
module.exports={simulate};
if(require.main===module) createInterface({input:process.stdin}).on("line",line=>{
  const result=simulate(JSON.parse(line).sample);
  process.stdout.write(JSON.stringify(result)+"\n");
});
