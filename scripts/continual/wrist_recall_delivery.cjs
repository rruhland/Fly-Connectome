"use strict";
// CL1779. Grade a single preparation from a fixed earlier movement history.
const config=JSON.parse(require("node:fs").readFileSync(0,"utf8"));
require("./plant_switch.cjs").install(config.curves);
const {plant}=require("./recall_plant.cjs");
const {ready,degrees}=require("./delayed_contacts.cjs");
const {minus,scale}=require("./action_identity.cjs");
const {quantize}=require("./execution_memory.cjs");
const {target}=require("./remount_play.cjs");
const {update}=require("./return_motion.cjs");

function replay(commands, estimate) {
  let last,goal;
  const tick=plant((given,q)=>{
    const encoder=scale(minus(q,ready),degrees).map(quantize);
    last=given??update("coordinated",goal,last,encoder);
    return {issued:last,encoder};
  },config.sign,config.alternate);
  for (const command of commands) tick(command);
  const run=[];
  for (let part=0;part<2;part++){
    goal=target(estimate,last,false);
    for (let i=0;i<30;i++){
      const {issued,encoder,measured}=tick(null);
      run.push({issued,encoder,measured});
    }
    if (goal.some((v,j)=>v!==last[j])) throw Error("Unfinished preparation");
  }
  return run;
}
const trials=config.prefixes.map(p=>p.estimates.map(e=>replay(p.commands,e)));
process.stdout.write(JSON.stringify(trials));
