"use strict";
// CL802. Simulated Ready alignment only. The absolute command limits
// remain fixed when the motor adopts a new local reference.
const {createInterface}=require("node:readline");
const {actor}=require("./flight_direction.cjs");
const {wrap}=require("./lift_interval.cjs");
const {check,add,minus}=require("./action_identity.cjs");
const {degrees}=require("./delayed_contacts.cjs");
const {limitWrite,step,clamp,quantize}=require("./execution_memory.cjs");

function reference(estimate) {
  const v=clamp(quantize(-(estimate??0)/3),-11*step,11*step);
  return [0,v,v,v,0];
}
function create({estimate,sign,swap}) {
  const origin=reference(estimate);
  let prev=[0,0,0,0,0];
  function configure(control) {
    const receive=control.learner.accept.bind(control.learner);
    control.learner.accept=next=>{
      // Correct the pitch taps just computed by Joint.receipt before
      // recording the reference with the common response learner.
      const absolute=limitWrite(add(next,origin),prev);
      for(let j=1;j<=3;j++) {
        const delivered=absolute[j]-origin[j];
        control.tracks[j-1].inputs[0]+=delivered-next[j];
        next[j]=delivered;
      }
      receive(next);
    };
  }
  const run=actor("plain",null,configure);
  const tick=wrap((obs,q)=>{
    if(obs===null) {
      const target=origin.map((v,j)=>prev[j]+clamp(v-prev[j],-2*step,2*step));
      prev=limitWrite(target,prev);
      return {issued:prev};
    }
    const out=run(obs,add(q,origin,-1/degrees));
    const absolute=add(out.issued,origin);
    check(limitWrite(absolute,prev).every((v,i)=>v===absolute[i]),"Invalid receipt");
    prev=absolute;
    return {...out,issued:absolute};
  },sign,swap);
  const prep=Array.from({length:30},()=>tick(null));
  check(prev.every((v,j)=>v===origin[j]),"Ready target not reached");
  return {prep,origin,tick};
}
module.exports={reference,create};
if(require.main===module) {
  let state;
  createInterface({input:process.stdin}).on("line",line=>{
    const {role,sample}=JSON.parse(line);
    if(role) state=create(role);
    const value=role?{origin:state.origin,prep:state.prep}:state.tick(sample);
    process.stdout.write(JSON.stringify(value)+"\n");
  });
}
