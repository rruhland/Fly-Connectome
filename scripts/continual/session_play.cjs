"use strict";
// CL998. One actuator per uninterrupted session, with separate Ready requests.
const {createInterface}=require("node:readline");
const {ready,degrees}=require("./delayed_contacts.cjs");
const {check,minus,scale}=require("./action_identity.cjs");
const {quantize}=require("./execution_memory.cjs");
const {plant}=require("./recall_plant.cjs");
const {update}=require("./return_motion.cjs");
const {play}=require("./continuous_ready.cjs");

function session({sign,mechanics}) {
  let last,controller;
  const tick=plant((msg,q)=>{
    const encoder=scale(minus(q,ready),degrees).map(quantize);
    if(msg.warm) return {issued:last=msg.warm,encoder};
    if(msg.pause) return {issued:last,encoder};
    if(msg.recover) {
      last=update("coordinated",controller.origin,last,encoder);
      return {issued:last,encoder};
    }
    const out=controller.act(msg,q);
    last=out.issued;
    return out;
  },sign,mechanics);
  return (role,sample)=>{
    if(role?.pause) {
      const warm=role.commands.map(warm=>tick({warm}));
      const idle=Array.from({length:10},()=>tick({pause:true}));
      return {warm,idle};
    }
    if(role) {
      controller=play(role);
      const prep=Array.from({length:30},()=>tick({recover:true}));
      check(controller.origin.every((v,i)=>v===last[i]),"Unfinished return");
      return {origin:controller.origin,prep};
    }
    return tick(sample);
  };
}
module.exports={session};
if(require.main===module) {
  let send;
  createInterface({input:process.stdin}).on("line",line=>{
    const {role,sample}=JSON.parse(line);
    if(role?.commands?.length) send=session(role);
    process.stdout.write(JSON.stringify(send(role,sample))+"\n");
  });
}
