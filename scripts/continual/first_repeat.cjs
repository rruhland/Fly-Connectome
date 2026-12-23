"use strict";
// CL736. No correction using camera drift on this replicate.
const {createInterface}=require("node:readline");
const {check}=require("./action_identity.cjs");
const {policy}=require("./exposure_motor.cjs");
const {Preview}=require("./rebound_preview.cjs");
const {Flight,opening}=require("./first_flight.cjs");
const {environment}=require("./recorded_motion.cjs");

function actor(role) {
  check(["lead","early","locked"].includes(role),"Unknown controller");
  const fixed=role==="locked";
  const effect=new Preview(fixed?"constant":"lead");
  effect.view={};
  if(fixed) effect.role="frozen";
  const observe=effect.observe.bind(effect);
  effect.observe=(now,q,fit)=>{
    const effort=observe(now,q,fit);
    if(role!=="lead") opening(effect,now);
    return effort;
  };
  const motor=policy(fixed?"fixed":"clock",effect,undefined,new Flight(effect,false));
  return (obs,q)=>{
    const out=motor(obs,q);
    return {...out,opening:effect.open??null};
  };
}

const create=(role,sign,swap)=>environment(actor(role),sign,swap);
module.exports={create};
if(require.main===module) {
  let trial;
  createInterface({input:process.stdin}).on("line",line=>{
    const msg=JSON.parse(line);
    if(msg.role) trial=create(msg.role.role,msg.role.sign,msg.role.swap);
    process.stdout.write(JSON.stringify(trial(msg.sample))+"\n");
  });
}
