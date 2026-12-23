"use strict";
// CL715. Reissue saved targets, extending each hold for observation only.
const {readFileSync}=require("node:fs");
const {encoder,minus,scale,check}=require("./action_identity.cjs");
const {ready,degrees,arm,pose}=require("./delayed_contacts.cjs");
const {path}=require("./causal_impact.cjs");
function load(name) {return JSON.parse(readFileSync("artifacts/"+name,"utf8"));}
const gain=load("cl696_desk_response/results.json").gain;
const home=pose(ready),motor=arm(gain,"curve",false);
const trial=load("cl714_flexible_desk/case-"+process.argv[2]+".json").find(
  x=>x.kind==="drop" && x.flex && x.role==="direct");
const observations=[];
let q=ready;
for(let t=-15;t<=60;t++) {
  const data=trial.trace[Math.min(t+15,trial.trace.length-1)];
  if (t<=45) check(scale(minus(q,ready),degrees).every((v,i)=>v===data.q[i]),"Replay differs");
  const height=1000*(pose(encoder(q))[2]-home[2]);
  const after=motor(data.u);
  const steps=path(motor.plant,q,after).map(p=>[p.fraction,p.gravity,
    ...minus(p.pose.slice(0,3),home.slice(0,3)),...p.pose.slice(3)]);
  observations.push({t,height,steps,u:data.u});
  q=after;
}
console.log(JSON.stringify(observations));
