"use strict";
// CL1128. Each offer gets a single optical estimate from prior receipts.
const first=require("./first_flight.cjs");
const {check}=require("./action_identity.cjs");
let ratio;
function opening(effect,now){
  const cue=estimate(effect,now,ratio);
  if(cue)effect.open=cue;
}
first.opening=opening;
const {step}=require("./unbroken_response.cjs");
// Load the original estimate after registering the callback used by this player.
const {estimate}=require("./one_setup.cjs");
first.opening=opening;
function run(role,sample){
  if(role && !role.pause){
    ratio=role.opticalPrior;
    check(Number.isFinite(ratio) && ratio>=.4 && ratio<=1.05,"Invalid rebound estimate");
  }
  return step(role,sample);
}
module.exports={run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
