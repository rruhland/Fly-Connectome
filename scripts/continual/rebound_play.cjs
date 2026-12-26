"use strict";
// The old receipt loop holds one reference to the readout across all releases.
// Replace coefficients at the start of a new release, never during a stroke.
require("./elbow_actuator.cjs").install();
require("./cycle_actuator.cjs").install=()=>{};
const player=require("./changing_arm.cjs");
let fit;
require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  if(role?.commands?.length)fit=role.choice;
  if(role&&!role.pause){
    if(!fit || role.pitch.length!==44 || !role.pitch.every(Number.isFinite))
      throw Error("Missing joint function");
    fit.motor={one:role.pitch,pair:role.pitch};
  }
  process.stdout.write(JSON.stringify(player.run(role,sample))+"\n");
});
