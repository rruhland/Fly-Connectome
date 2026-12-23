"use strict";
// CL729. Environment only. A public recorded perturbation drives both the
// measured joint and its forward kinematics. No use by the motor policy.
const {createInterface}=require("node:readline");
const {execFileSync}=require("node:child_process");
const {parse}=require("./desk_response.cjs");
const {policy}=require("./exposure_motor.cjs");
const {Preview,ForecastRecovery}=require("./rebound_preview.cjs");
const {Credit}=require("./motion_credit.cjs");
const {check,encoder,minus,scale,add,norm,arr}=require("./action_identity.cjs");
const {step,clamp}=require("./execution_memory.cjs");
const {path}=require("./causal_impact.cjs");
const {pose,ready,arm,degrees}=require("./delayed_contacts.cjs");
const origin=pose(ready).slice(0,3);
const gain=require("../../artifacts/cl696_desk_response/results.json").gain;
const object="aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91:artifacts/real_bouncing/desk65/readings.csv";

function disturbance() {
  const tape=parse(execFileSync("git",["show",object],{encoding:"utf8"})).find(t=>t[0].id===56);
  const tail=tape.slice(tape.findLastIndex(r=>r.wrote)), a=tail[0],b=tail.at(-1);
  check(tail.length===12 && tail.every(r=>norm(r.u)===0),"Unexpected target history");
  return tail.map(r=>({t:r.t-a.t,x:minus(r.q,add(a.q,minus(b.q,a.q),(r.t-a.t)/(b.t-a.t)))}));
}

const wave=disturbance();
class Residual {
  constructor(polarity) {
    this.polarity=polarity;
    this.travel=0;
    this.onset=null;
    this.last=0;
  }
  observe(i,angle) {
    const change=angle-this.last;
    if(this.travel*change<=0) {
      if(this.onset===null && Math.abs(this.travel)>=4*step) this.onset=i+.21;
      this.travel=0;
    }
    this.travel+=change;
    this.last=angle;
  }
  at(t) {
    const age=(t-this.onset)*1000/30;
    if(!this.polarity || this.onset===null || age<=0 || age>=wave.at(-1).t) return [0,0,0,0,0];
    const i=wave.findIndex(r=>r.t>=age),a=wave[i-1],b=wave[i];
    const x=add(a.x,minus(b.x,a.x),(age-a.t)/(b.t-a.t));
    return [0,...scale(x,this.polarity/degrees),0];
  }
}

// Recover the pre-perturbation angles at the CL703 substep boundaries,
// checking the resulting pose against the unchanged simulator path.
function angles(plant,q0,q1) {
  const mid=arr(3,a=>{
    const row=plant.response[plant.permutation[a]];
    let x=0;
    for(let k=1;k<plant.steps.length;k++) x+=plant.steps[k][a]*row[Math.min(k,row.length)-1];
    return ready[a+1]+x/degrees;
  });
  return f=>{
    const q=add(q0,minus(q1,q0),clamp((f-.21)/.79,0,1));
    for(let i=1;i<=3;i++) q[i]=f<=.96?q0[i]+(mid[i-1]-q0[i])*(f/.96)
      :mid[i-1]+(q1[i]-mid[i-1])*((f-.96)/(1-.96));
    return q;
  };
}

function create(role,polarity) {
  check(["base","lead"].includes(role) && [-1,0,1].includes(polarity),"Invalid study condition");
  const effect=new Preview(role);
  const actor=role==="base"?new ForecastRecovery(effect):new Credit(effect,role);
  const play=policy("clock",effect,undefined,actor);
  return environment(play,polarity);
}

// Only the environment sees the disturbance direction and arm configuration.
function environment(play,polarity,swap=false) {
  check([-1,0,1].includes(polarity),"Invalid disturbance");
  const motor=arm(gain,"curve",swap);
  const residual=new Residual(polarity);
  let q=ready,j=0;
  return observation=>{
    const actual=add(q,residual.at(j));
    const cmd=play(observation,encoder(actual));
    residual.observe(j,cmd.issued[1]);
    const after=motor(cmd.issued);
    const original=angles(motor.plant,q,after);
    const steps=path(motor.plant,q,after).map(p=>{
      const nominal=original(p.fraction),offset=residual.at(j+p.fraction);
      check(norm(minus(pose(nominal),p.pose))<1.e-11,"Nominal path mismatch");
      const frame=norm(offset)?pose(add(nominal,offset)):p.pose;
      return [p.fraction,p.gravity,...minus(frame.slice(0,3),origin),...frame.slice(3)];
    });
    const measured=scale(minus(actual,ready),degrees);
    q=after;j++;
    return {...cmd,measured,steps,onset:residual.onset};
  };
}
module.exports={Residual,wave,create,environment};
if(require.main===module) {
  let step;
  createInterface({input:process.stdin}).on("line",line=>{
    const msg=JSON.parse(line);
    if(msg.role) step=create(msg.role.name,msg.role.polarity);
    process.stdout.write(JSON.stringify(step(msg.sample))+"\n");
  });
}
