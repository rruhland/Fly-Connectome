"use strict";
// CL749. Keep the learned motor and replace only the requested shaft angle.
const {createInterface}=require("node:readline");
const {direct,actor}=require("./joint_moments.cjs");
const {check}=require("./action_identity.cjs");
const {clamp}=require("./execution_memory.cjs");
const {degrees}=require("./delayed_contacts.cjs");
const {environment}=require("./recorded_motion.cjs");
const gravity=-require("../../artifacts/cl666_motion_frame/results.json").symmetric[0][3];
const jump=2*Math.sqrt(2*gravity*.16);

function policy(role,readout=direct,adaptation="online") {
  check(["original","drift","center"].includes(role),"Unknown arm");
  let view;
  function adjust(weights,history,angle,h,pitch,speed) {
    let aim=pitch;
    if(view && role!=="original") {
      const projected=view.y+h/30*view.vy;
      const lateral=view.vy+(role==="center"?projected/.36:0);
      aim=clamp(-degrees*lateral/jump,-4,4);
    }
    return {...readout(weights,history,angle,h,aim,speed),aim};
  }
  const act=actor(adaptation,adjust);
  return (obs,q)=>{
    view=obs.shaft;
    return act(obs,q);
  };
}
const create=(role,sign,swap)=>environment(policy(role),sign,swap);
module.exports={create,policy};
if(require.main===module) {
  let step;
  createInterface({input:process.stdin}).on("line",line=>{
    const msg=JSON.parse(line);
    if(msg.role) step=create(msg.role.role,msg.role.sign,msg.role.swap);
    process.stdout.write(JSON.stringify(step(msg.sample))+"\n");
  });
}
