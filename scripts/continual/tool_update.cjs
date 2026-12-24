"use strict";
// CL817. Independent joint and tool response memory on a continuous simulation.
const {createInterface}=require("node:readline");
const {ready,degrees}=require("./delayed_contacts.cjs");
const {Motion}=require("./motion_credit.cjs");
const {check,arr,minus,add,scale}=require("./action_identity.cjs");
const {actor}=require("./flight_direction.cjs");
const {update}=require("./return_motion.cjs");
const {wrap}=require("./lift_interval.cjs");
const {limitWrite,quantize}=require("./execution_memory.cjs");
const {Surface}=require("./face_response.cjs");
const {coupled}=require("./common_lift.cjs");
const {solve}=require("./desk_response.cjs");
const bank=require("../../artifacts/cl758_table_tool/prior.json");

function condition(surface,priors=bank) {
  const A=surface.A.map((row,i)=>row.map((x,j)=>i===j?x+36:x));
  return priors.map(prior=>solve(A,add(surface.b,prior,36)));
}

function create({sign,swap,origin,role},configureEffect=null) {
  check(["update","shift","unchanged"].includes(role),"Invalid assignment");
  const all=arr(3,()=>new Motion());
  const past=new Surface(role==="shift"?"broken":"pool"),live=new Surface("encoder");
  let prev=[0,0,0,0,0],recover=false,run=null,filters;
  function configure(control) {
    control.tracks.forEach((m,i)=>{
      const {A,b,weights}=all[i];
      Object.assign(m,JSON.parse(JSON.stringify({A,b,weights})));
    });
    const prior=control.readout;
    control.readout=(w,history,angle,h,pitch,speed)=>{
      const a=prior(w,history,angle,h,pitch,speed);
      return {...a,...coupled(live,filters,w,history,angle,h,a.aim,a.demand)};
    };
    if(configureEffect) configureEffect(control.effect,past,live,control);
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
    const encoder=scale(minus(q,ready),degrees).map(quantize);
    if(!run) {
      if(msg.view) past.add(msg.view.now,minus(encoder,origin).slice(1,4),msg.view.frames);
      if(msg.ready) recover=true;
      all.forEach((m,i)=>m.observe(encoder[i+1],true));
      if(!msg.obs) {
        check(recover!==!!msg.receipt,"Receipt and Ready intervals must be separate");
        const issued=recover?update("coordinated",origin,prev,encoder):msg.receipt;
        all.forEach((m,i)=>m.accept(issued[i+1]-prev[i+1]));
        prev=issued;
        return {issued,encoder};
      }
      check(recover && prev.every((x,i)=>x===origin[i]),"Missing separate return");
      filters=role==="unchanged"?bank:condition(past);
      run=actor("plain",null,configure);
    }
    check(msg.obs && !msg.receipt && !msg.ready && !msg.view,"Invalid offer");
    const local=add(q,origin,-1/degrees);
    live.add(msg.obs.now,scale(minus(local,ready),degrees).slice(1,4),[]);
    const out=run(msg.obs,local);
    const issued=add(out.issued,origin);
    check(limitWrite(issued,prev).every((x,i)=>x===issued[i]),"Invalid command");
    prev=issued;
    return {...out,issued,...(msg.obs.now===-.5?{filters,samples:past.n}:{})};
  },sign,swap);
}
module.exports={condition,create};
if(require.main===module) {
  let tick;
  createInterface({input:process.stdin}).on("line",line=>{
    const {role,sample}=JSON.parse(line);
    if(role) tick=create(role);
    process.stdout.write(JSON.stringify(tick(sample))+"\n");
  });
}
