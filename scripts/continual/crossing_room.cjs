"use strict";
// CL737. Evaluator-only playback of a supplied sequence of bounded writes.
const {createInterface}=require("node:readline");
const {check}=require("./action_identity.cjs");
const {environment}=require("./recorded_motion.cjs");
const {limitWrite}=require("./execution_memory.cjs");
let step,previous;
createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  if(role) {
    previous=Array(5).fill(0);
    step=environment(issued=>({issued}),role.sign,role.swap);
  }
  check(sample.length===5 && limitWrite(sample,previous).every((x,i)=>x===sample[i]),"Invalid receipt");
  previous=sample;
  process.stdout.write(JSON.stringify(step(sample))+"\n");
});
