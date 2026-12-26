"use strict";
// CL1219. Both readouts share the CL1217 path except for the opening request.
const {Joint}=require("./joint_moments.cjs");
const original=Joint.prototype.receipt;
const player=require("./learned_opening.cjs");
const learned=Joint.prototype.receipt;
let adaptive;
Joint.prototype.receipt=function(issued){
  return (adaptive?learned:original).call(this,issued);
};
function run(role,sample){
  if(role && !role.pause){
    if(typeof role.useOpening!=="boolean")throw Error("Missing opening mode");
    adaptive=role.useOpening;
  }
  return player.run(role,sample);
}
module.exports={run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
