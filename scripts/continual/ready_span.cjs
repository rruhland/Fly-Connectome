"use strict";
// CL1181. Same public reference as CL1170, with a second interval before release.
const {Joint}=require("./joint_moments.cjs");
const {check}=require("./action_identity.cjs");
const common=require("./common_lift.cjs");
const first=require("./first_flight.cjs");
const coupled=common.coupled;
common.coupled=(...args)=>common.coupled(...args);
first.opening=(...args)=>first.opening(...args);
const ready=require("./learned_ready.cjs");
common.coupled=coupled;
let previous;
ready.reference=estimate=>target(estimate,previous,false);
const player=require("./exit_memory.cjs");
// The session has captured the reference callback. Now load the original
// reference calculation and the CL1177 active motor without changing that session.
const saved=first.opening,reference=ready.reference;
const {target}=require("./remount_play.cjs");
first.opening=saved;
ready.reference=reference;
const ordinary=Joint.prototype.receipt;
require("./opening_drive.cjs");
check(Joint.prototype.receipt!==ordinary,"Missing drive");
function run(role,sample){
  if(role?.pause){
    const out=player.run(role,sample);
    previous=out.idle.at(-1).issued;
    return out;
  }
  if(!role)return player.run(role,sample);
  check(typeof role.drive==="boolean" && role.releaseShift===0,"Missing preparation context");
  const a=player.run(role,null);
  if(role.drive)previous=a.origin;
  const b=player.run(role,null);
  return {...b,prep:[...a.prep,...b.prep]};
}
module.exports={run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
