"use strict";
require("./elbow_actuator.cjs").install();
const player=require("./compact_transfer.cjs");
require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(player.run(role,sample))+"\n");
});
