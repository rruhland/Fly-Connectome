"use strict";
// CL725. Factor just the provisional command. Do not change the ratio
// estimate, optical labels, expiry, or subsequent measured update.
const {createInterface}=require("node:readline");
const {episode}=require("./exposure_motor.cjs");
const {Preview,ForecastRecovery}=require("./rebound_preview.cjs");
const {clamp}=require("./execution_memory.cjs");
const {check}=require("./action_identity.cjs");
const gravity=-require("../../artifacts/cl666_motion_frame/results.json").symmetric[0][3];

class Split extends Preview {
  observe(now,q,fit) {
    const adjustment=super.observe(now,q,fit);
    const cue=this.cue;
    if(cue && cue.at===now) {
      const rise=-cue.ratio*this.last.incoming;
      const time=this.last.time+2*rise/gravity;
      const frame=(Math.sqrt(2*gravity*.16)-rise)/2;
      const effort=clamp(frame+this.slope()*(-rise-frame),-.45,.45);
      if(time>now && time-now<14/30 && rise>.25) {
        if(["deadline","both"].includes(this.mode)) cue.time=time;
        if(["effort","both"].includes(this.mode)) cue.effort=effort;
      }
    }
    return adjustment;
  }
}

function create(role,swap) {
  check(["base","full","deadline","effort","both"].includes(role),"Unknown condition");
  const effect=new Split(role);
  return episode("clock",effect,undefined,new ForecastRecovery(effect),swap);
}
module.exports={create,Split};
if(require.main===module) {
  let step;
  createInterface({input:process.stdin}).on("line",line=>{
    const msg=JSON.parse(line);
    if(msg.role) step=create(msg.role.name,msg.role.swap);
    process.stdout.write(JSON.stringify(step(msg.sample))+"\n");
  });
}
