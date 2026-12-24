"use strict";
// Public-channel adapter for CL854 mechanics, including the unchanged play arm.
const {check,add,minus,scale}=require("./action_identity.cjs");
const {step,limitWrite,clamp,quantize}=require("./execution_memory.cjs");
const {ready,degrees}=require("./delayed_contacts.cjs");
const {actor}=require("./flight_direction.cjs");
const {reference}=require("./learned_ready.cjs");
const {listen}=require("./response_controls.cjs");
const {plant}=require("./recall_plant.cjs");

function policy(estimate,configure) {
  const origin=reference(estimate);
  let prev=[0,0,0,0,0],delay=null;
  const run=actor("plain",null,control=>{
    const e=control.effect;
    const observe=e.observe.bind(e);
    e.observe=(now,q,fit)=>{
      if(fit) fit.time+=1/30-delay;
      return observe(now,q,fit);
    };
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
    configure(control);
  });
  function act(obs,q) {
    const encoder=scale(minus(q,ready),degrees).slice(1,4).map(quantize);
    let out={};
    if(obs===null) {
      const target=origin.map((v,j)=>prev[j]+clamp(v-prev[j],-2*step,2*step));
      prev=limitWrite(target,prev);
    } else {
      if(delay===null) {
        check(obs.delay>=.02 && obs.delay<=.08,"Missing clock");
        delay=obs.delay;
      } else check(obs.delay===undefined,"Repeated clock");
      out=run(obs,add(q,origin,-1/degrees));
      const absolute=add(out.issued,origin);
      check(limitWrite(absolute,prev).every((v,i)=>v===absolute[i]),"Invalid receipt");
      prev=absolute;
      out={...out,mass:[1]};
    }
    return {...out,issued:prev,encoder};
  }
  return {act,origin};
}

function serve(configure) {
  listen(({sign,mechanics,swap,estimate,variant})=>{
    check(!swap,"Unexpected lens configuration");
    const {act,origin}=policy(estimate,c=>configure(c,variant));
    const tick=plant(act,sign,mechanics);
    const prep=Array.from({length:30},()=>tick(null));
    check(origin.every((x,i)=>x===prep.at(-1).issued[i]),"Incomplete adjustment");
    return {origin,prep,tick};
  });
}
module.exports={policy,serve};
