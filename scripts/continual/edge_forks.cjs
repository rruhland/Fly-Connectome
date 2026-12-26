"use strict";
// CL1452. Inject a measurement offset into the departure observation only.
// The standard motor and camera controller receive their original inputs.
const {run,reuse}=require("./renew_motion.cjs");
const {slow}=require("./pitch_coast.cjs");
let beyond=false,offset=0;
require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  if(role&&!role.pause){
    beyond=false;
    offset=role.alertOffset;
    delete role.alertOffset;
    if(![0,.010].includes(offset))throw Error("Invalid sensor comparison");
  }
  if(sample)beyond ||= sample.samples.some(p=>p&&Math.abs(p.y+offset)>.076);
  const out=run(role,sample,(...args)=>beyond?slow(args[5]):reuse(...args));
  process.stdout.write(JSON.stringify(out)+"\n");
});
