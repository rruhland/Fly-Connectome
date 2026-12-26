"use strict";
// CL1184. Retain all calibration updates before freezing the startup comparison.
const {Joint}=require("./joint_moments.cjs");
const passive=Joint.prototype.receipt;
const player=require("./ready_span.cjs");
Joint.prototype.receipt=passive;
const {Observer}=require("./position_response.cjs");
const observe=Observer.prototype.observe;
let preparing=false;
Observer.prototype.observe=function(q,update){
  return observe.call(this,q,preparing || update);
};
function run(role,sample) {
  if(role?.commands?.length)preparing=true;
  const out=player.run(role,sample);
  if(role && !role.pause)preparing=false;
  return out;
}
module.exports={run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
