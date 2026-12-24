"use strict";
// CL828. The actuator transformation is confined to the simulator.
const {actor}=require("./flight_direction.cjs");
const {listen}=require("./lift_interval.cjs");
const {environment}=require("./recorded_motion.cjs");
const {Recurring}=require("./repeat_settling.cjs");
const {check,minus,scale}=require("./action_identity.cjs");
const {Surface}=require("./face_response.cjs");
const {coupled}=require("./common_lift.cjs");
const {ready,degrees}=require("./delayed_contacts.cjs");
const terminal=require("../../artifacts/cl696_desk_response/results.json").gain.map(x=>x.at(-1));
const zero=Array.from({length:4},()=>Array(8).fill(0));

function player(frozen,empty) {
  const face=new Surface("encoder");
  const act=actor("plain",null,c=>{
    if(frozen) c.role="frozen";
    if(empty) {
      const read=c.readout;
      c.readout=(w,u,q,h,p,v)=>{
        const out=read(w,u,q,h,p,v);
        return {...out,...coupled(face,zero,w,u,q,h,out.aim,out.demand)};
      };
    }
  });
  return (obs,q)=>{
    if(empty) face.add(obs.now,scale(minus(q,ready),degrees).slice(1,4),[]);
    return act(obs,q);
  };
}

function plant(policy,sign,reduced,direction=0) {
  // Retain exactly the issued reference in public history. The response
  // is linear, so scaling the internal pitch targets restores the original
  // unnormalized gains at every substep including between read times.
  let issued;
  const effect=new Recurring(sign);
  // CL833 may pin the direction before any motion. Default CL753 uses
  // the first qualifying movement to set direction.
  effect.direction=direction;
  const advance=effect.observe.bind(effect);
  effect.observe=i=>advance(i,issued[1]);
  const tick=environment((obs,q)=>{
    const out=policy(obs,q);
    issued=out.issued;
    const target=issued.map((x,i)=>reduced && i>=1 && i<=3 ? x*terminal[i-1] : x);
    return {...out,issued:target};
  },sign,false,effect);
  return obs=>{
    const result=tick(obs);
    return {...result,issued,events:effect.events.length};
  };
}
function create({role,sign,swap}) {
  check(!swap && ["normalized","learn","frozen","empty"].includes(role),"Unsupported response");
  return plant(player(role==="frozen",role==="empty"),sign,role!=="normalized");
}
module.exports={create,player,plant};
if(require.main===module) listen(create);
