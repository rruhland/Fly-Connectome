"use strict";
// CL1238. Same optical examples and memory, compact deployment.
const reference=require("./response_blend.cjs");
const {Joint}=require("./joint_moments.cjs");
const base=Joint.prototype.receipt;
const revised=require("./cue_play.cjs");
const correct=Joint.prototype.receipt;
const learn=revised.Memory.prototype.learn;
let mode;
revised.Memory.prototype.learn=function(x,y){
  this.update=mode==="updating" || mode==="startup";
  return learn.call(this,x.slice(0,this.w.length),y);
};
function run(role,sample){
  if(role?.commands?.length){
    mode=role.revision;
    if(!["updating","startup","compact","reference"].includes(mode))throw Error("Missing comparison");
    Joint.prototype.receipt=mode==="reference"?base:correct;
  }
  return (mode==="reference"?reference:revised).run(role,sample);
}
module.exports={run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
