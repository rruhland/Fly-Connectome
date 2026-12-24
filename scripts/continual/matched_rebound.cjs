"use strict";
// CL835. No perception, policy or re-simulation of the ball.
const {plant}=require("./drive_gain.cjs");
const {createInterface}=require("node:readline");
createInterface({input:process.stdin}).on("line",line=>{
  const {commands,sign}=JSON.parse(line);
  const result=[sign,0].map(value=>{
    const step=plant(issued=>({issued}),value,true,1);
    return commands.map(cmd=>step(cmd).measured);
  });
  process.stdout.write(JSON.stringify(result)+"\n");
});
