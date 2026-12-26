"use strict";
// CL1178. Same two controllers, with no knowledge of the intervention.
const {Joint}=require("./joint_moments.cjs");
const ordinary=Joint.prototype.receipt;
require("./opening_drive.cjs");
const opening=Joint.prototype.receipt;
const player=require("./remount_play.cjs");
const {check}=require("./action_identity.cjs");
function run(role,sample) {
  if(role && !role.pause) {
    check(typeof role.drive==="boolean","Missing motor choice");
    Joint.prototype.receipt=role.drive?opening:ordinary;
  }
  return player.run(role,sample);
}
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
