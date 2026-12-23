"use strict";
// CL720. Use the same transferred acceleration with two measured points on a rise.
const {createInterface}=require("node:readline");
const {episode,forecast}=require("./exposure_motor.cjs");
const {Response}=require("./impact_receipt.cjs");
const {check}=require("./action_identity.cjs");

function rising(window) {
  const two=window.length===2 && window[0].vz>0 && window[1].vz>0 && window[1].z>window[0].z;
  return forecast(window,two?2:3);
}

class FirstEffect extends Response {
  slope() {
    if(this.count>0) this.firstSlope??=super.slope();
    return this.firstSlope??super.slope();
  }
}

function make(role) {
  check(["three","two","first","table","fixed"].includes(role),"Unknown role");
  const effect=role==="first"?new FirstEffect("online"):new Response(role==="table"?"frozen":"online");
  return episode(role==="fixed"?"fixed":"clock",effect,role==="three"?forecast:rising);
}
module.exports={rising,FirstEffect,make};
if(require.main===module) {
  let step;
  createInterface({input:process.stdin}).on("line",line=>{
    const msg=JSON.parse(line);
    if(msg.role) step=make(msg.role);
    process.stdout.write(JSON.stringify(step(msg.sample))+"\n");
  });
}
