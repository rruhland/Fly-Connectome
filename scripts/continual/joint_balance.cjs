"use strict";
// CL986. Redistribute a single direct command along a redundant pitch direction.
const {step,limitWrite}=require("./execution_memory.cjs");
const {reference}=require("./learned_ready.cjs");
const {add,check,dot}=require("./action_identity.cjs");
const {lever}=require("./face_response.cjs");
const direction=[3,-2,-1];
check(Math.abs(dot(direction,lever)*step)<.02,"Unexpected nominal lever");

function distribute(raw,prev,before,origin) {
  const velocity=raw.map((x,i)=>x-prev[i]);
  const ideal=dot(direction,velocity.map((v,i)=>before[i]/2-v))/dot(direction,direction);
  const n=ideal>.5?1:ideal<-.5?-1:0;
  const proposed=raw.map((x,i)=>x+n*direction[i]);
  const allowed=proposed.every((x,i)=>Math.abs(x)<=34 && Math.abs(x-origin[i])<=34 &&
    Math.abs(x-prev[i])<=8);
  return {n:allowed?n:0,output:allowed?proposed:raw};
}

const flight=require("./flight_direction.cjs"),actor=flight.actor;
let context;
function install(c,{origin}) {
  const accept=c.learner.accept.bind(c.learner);
  const counts=v=>v.slice(1,4).map(x=>x/step);
  const zero=counts(origin);
  c.learner.accept=next=>{
    const prev=add(c.learner.sent,origin);
    const raw=counts(limitWrite(add(next,origin),prev));
    const before=c.tracks.map(m=>m.inputs[1]/step);
    const {n,output}=distribute(raw,counts(prev),before,zero);
    context.note={raw,n};
    output.forEach((x,i)=>{
      const delivered=(x-zero[i])*step;
      c.tracks[i].inputs[0]+=delivered-next[i+1];
      next[i+1]=delivered;
    });
    accept(next);
  };
}
flight.actor=(name,cal,configure)=>actor(name,cal,c=>{configure(c);install(c,context);});
const {play}=require("./roll_gap.cjs");
const {plant}=require("./recall_plant.cjs");
require("./response_controls.cjs").listen(header=>{
  context={origin:reference(header.estimate)};
  const {act,origin}=play({...header,method:"retain"});
  const tick=plant(act,header.sign,header.mechanics);
  return {origin,prep:Array.from({length:30},()=>tick(null)),tick:obs=>{
    context.note=null;
    const row=tick(obs);
    return {...row,balance:context.note};
  }};
});
