"use strict";
// CL1183. Same motor and preparation as CL1181, including the wide comparison.
const {Joint}=require("./joint_moments.cjs");
const passive=Joint.prototype.receipt;
const player=require("./ready_span.cjs");
const active=Joint.prototype.receipt;
const {check}=require("./action_identity.cjs");
function run(role,sample) {
  if(role && !role.pause) {
    check(typeof role.passive==="boolean" && role.drive===true,"Missing motor choice");
    Joint.prototype.receipt=role.passive?passive:active;
  }
  return player.run(role,sample);
}
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
