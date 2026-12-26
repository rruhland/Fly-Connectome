"use strict";
// CL1339. Reuse the CL1336 controller under the earlier simulated arm.
require("./elbow_actuator.cjs").install();
require("./cycle_actuator.cjs").install=()=>{};
const player=require("./changing_arm.cjs");
require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(player.run(role,sample))+"\n");
});
