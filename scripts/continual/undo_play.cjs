"use strict";
// CL977. Learn which part of a proposed increment will be undone on the next frame.
const {step,limitWrite,clamp}=require("./execution_memory.cjs");
const {check,add}=require("./action_identity.cjs");
const {reference}=require("./learned_ready.cjs");
const flight=require("./flight_direction.cjs"),actor=flight.actor;
let context;

function install(c,{origin,model,role}) {
  const accept=c.learner.accept.bind(c.learner);
  const bins={},pending={};
  c.learner.accept=next=>{
    const prev=c.learner.sent;
    const desired=limitWrite(add(next,origin),add(prev,origin));
    if(c.effect.count>=2) {
      const raw=desired.slice(1,4).map(x=>x/step);
      context.note={raw,keys:[],weights:[]};
      for(let j=1;j<=3;j++) {
        const tracker=c.tracks[j-1],a=prev[j]+origin[j],delta=(desired[j]-a)/step;
        const before=tracker.inputs[1],prior=pending[j];
        if(role==="online" && prior) {
          const cell=bins[prior.key];
          cell[0]+=clamp((prior.desired-raw[j-1])/prior.delta,0,1);
          cell[1]++;
        }
        const h=c.note?Math.floor(c.note.h):-1;
        const key=[j,h,+!!c.effect.cue,+(delta*before<0),+(Math.abs(delta)>4)].join("/");
        const [s,n]=model.bins[key]??[0,0];
        const base=s/(n+2);
        const cell=bins[key]??=[2*base,2];
        const weight=role==="constant"?model.constant:cell[0]/cell[1];
        context.note.keys.push(key);
        context.note.weights.push(weight);
        pending[j]=delta?{delta,key,desired:raw[j-1]}:null;
        const reduced=desired[j]-origin[j]-Math.sign(delta)*Math.round(Math.abs(delta)*weight)*step;
        tracker.inputs[0]+=reduced-next[j];
        next[j]=reduced;
      }
    }
    accept(next);
  };
}
flight.actor=(name,cal,configure)=>actor(name,cal,c=>{configure(c);install(c,context);});
const {controller}=require("./body_diversity.cjs");
const {plant}=require("./recall_plant.cjs");
require("./response_controls.cjs").listen(header=>{
  check(["online","frozenUndo","constant"].includes(header.treatment),"Invalid treatment");
  context={model:header.cancel,role:header.treatment,origin:reference(header.estimate)};
  const {act,origin}=controller(header);
  const tick=plant(act,header.sign,header.mechanics);
  return {origin,prep:Array.from({length:30},()=>tick(null)),tick:obs=>{
    context.note=null;
    const row=tick(obs);
    return {...row,undo:context.note};
  }};
});
