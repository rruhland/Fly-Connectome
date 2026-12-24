"use strict";
// CL814. One mechanical simulation spanning an archived prefix, a separate
// assisted return and a second offer. Public channel only for motor memory.
const {createInterface}=require("node:readline");
const {ready,degrees}=require("./delayed_contacts.cjs");
const {Motion}=require("./motion_credit.cjs");
const {check,arr,minus,add,scale}=require("./action_identity.cjs");
const {actor}=require("./flight_direction.cjs");
const {update}=require("./return_motion.cjs");
const {wrap}=require("./lift_interval.cjs");
const {limitWrite,quantize}=require("./execution_memory.cjs");

function create({sign,swap,origin,role}) {
  const all=arr(3,()=>new Motion()),recovery=arr(3,()=>new Motion());
  let prev=[0,0,0,0,0],recover=false,run=null;
  check(["carry","reset","rotated","return"].includes(role),"Invalid study condition");
  function configure(control) {
    const source=role==="return"?recovery:all;
    if(role!=="reset") {
      control.tracks.forEach((m,i)=>{
        const {A,b,weights}=source[role==="rotated"?(i+1)%3:i];
        Object.assign(m,JSON.parse(JSON.stringify({A,b,weights})));
      });
    }
    const receive=control.learner.accept.bind(control.learner);
    control.learner.accept=next=>{
      const bounded=limitWrite(add(next,origin),prev);
      for(let j=1;j<=3;j++) {
        const delivered=bounded[j]-origin[j];
        control.tracks[j-1].inputs[0]+=delivered-next[j];
        next[j]=delivered;
      }
      receive(next);
    };
  }
  return wrap((msg,q)=>{
    if(!run) {
      const encoder=scale(minus(q,ready),degrees).map(quantize);
      if(msg.ready) recover=true;
      const sources=recover?[all,recovery]:[all];
      for(const tracks of sources) tracks.forEach((m,i)=>m.observe(encoder[i+1],true));
      if(!msg.obs) {
        check(recover!==!!msg.receipt,"Receipt and Ready intervals must be separate");
        const issued=recover?update("coordinated",origin,prev,encoder):msg.receipt;
        for(const tracks of sources) tracks.forEach((m,i)=>m.accept(issued[i+1]-prev[i+1]));
        prev=issued;
        return {issued,encoder};
      }
      check(recover && prev.every((x,i)=>x===origin[i]),"Missing separate return");
      run=actor("plain",null,configure);
    }
    check(msg.obs && !msg.receipt && !msg.ready,"Invalid offer");
    const out=run(msg.obs,add(q,origin,-1/degrees));
    const issued=add(out.issued,origin);
    check(limitWrite(issued,prev).every((x,i)=>x===issued[i]),"Invalid command");
    prev=issued;
    return {...out,issued};
  },sign,swap);
}
module.exports={create};
if(require.main===module) {
  let tick;
  createInterface({input:process.stdin}).on("line",line=>{
    const {role,sample}=JSON.parse(line);
    if(role) tick=create(role);
    process.stdout.write(JSON.stringify(tick(sample))+"\n");
  });
}
