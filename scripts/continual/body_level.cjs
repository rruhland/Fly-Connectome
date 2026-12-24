"use strict";
// CL830. Use the CL802 supervised Ready adjustment on CL828 gains.
// Same bounds, with the settling response retained across the transition.
const {createInterface}=require("node:readline");
const {actor}=require("./flight_direction.cjs");
const {plant}=require("./drive_gain.cjs");
const {reference}=require("./learned_ready.cjs");
const {check,add,minus}=require("./action_identity.cjs");
const {degrees}=require("./delayed_contacts.cjs");
const {limitWrite,step,clamp}=require("./execution_memory.cjs");

function create({estimate,sign,swap,frozen=false},direction=0) {
  check(!swap && Number.isFinite(estimate),"Invalid preparation");
  const origin=reference(estimate);
  let prev=[0,0,0,0,0];
  function configure(control) {
    if(frozen) control.role="frozen";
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
  const tick=plant((obs,q)=>{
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
  },sign,true,direction);
  const prep=Array.from({length:30},()=>tick(null));
  check(prev.every((v,j)=>v===origin[j]),"Ready target not reached");
  return {prep,origin,tick};
}
function listen(direction=0) {
  let state;
  createInterface({input:process.stdin}).on("line",line=>{
    const {role,sample}=JSON.parse(line);
    if(role) state=create(role,direction);
    const value=role?{origin:state.origin,prep:state.prep}:state.tick(sample);
    process.stdout.write(JSON.stringify(value)+"\n");
  });
}
module.exports={reference,create,listen};
if(require.main===module) listen();
