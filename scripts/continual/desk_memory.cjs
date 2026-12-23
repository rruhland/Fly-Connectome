"use strict";
// CL722. A new process for each drop. Restore numerical statistics only.
const {createInterface}=require("node:readline");
const {episode}=require("./exposure_motor.cjs");
const {Recover}=require("./recovery.cjs");
const {Response}=require("./impact_receipt.cjs");
const {check}=require("./action_identity.cjs");
const optics=require("../../artifacts/cl666_motion_frame/results.json").symmetric;

function restore(role,memory) {
  const fixed=role==="fixed";
  const effect = new Response(fixed?"frozen":"online");
  const recover = new Recover("proportional","original",-optics[0][3]);
  if(memory.timing) {
    for(let j=0;j<5;j++) Object.assign(recover.memory[j],memory.timing[j]);
  }
  if(memory.response) {
    effect.sum=memory.response.sum;
    effect.mass=memory.response.mass;
  }
  return {effect,recover,execution:fixed?"fixed":"clock"};
}

function save(role,effect,recover) {
  const kept={};
  if(["carry","body"].includes(role)) kept.timing=recover.memory;
  if(["carry","effect"].includes(role)) kept.response={sum:effect.sum,mass:effect.mass};
  return kept;
}

module.exports={restore,save};
if(require.main===module) {
  let trial,role,step;
  createInterface({input:process.stdin}).on("line",line=>{
    const msg=JSON.parse(line);
    if(msg.role==="save") {
      process.stdout.write(JSON.stringify(save(role,trial.effect,trial.recover))+"\n");
      return;
    }
    if(msg.role) {
      check(!step,"One offer per process");
      role=msg.role.role;
      trial=restore(role,msg.role.memory);
      // Only the physical wrapper uses the plant permutation.
      step=episode(trial.execution,trial.effect,undefined,trial.recover,msg.role.swap);
    }
    process.stdout.write(JSON.stringify(step(msg.sample))+"\n");
  });
}
