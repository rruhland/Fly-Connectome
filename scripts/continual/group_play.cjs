"use strict";
// CL1383. The actuator is simulator-side. The policy sees learned weights and
// public motion estimates. Use the CL1336 safety, feedback and vision path.
require("./group_actuator.cjs").install();
require("./elbow_actuator.cjs").install=()=>{};
require("./cycle_actuator.cjs").install=()=>{};
const motor=require("./lift_choice.cjs"),direct=motor.choice;
motor.choice=function(fit,h,ratio,speed,body,...state){
  const x=Math.max(-1.5,Math.min(1.5,((body[0]+body[1]+body[2])/3-.46)/.2));
  const w=fit.motor.one.map((y,i)=>i<10?y+x*fit.motor.common[i]:y);
  return direct({w:fit.w,motor:{one:w,pair:w}},h,ratio,speed,body,...state);
};
const player=require("./changing_arm.cjs");
require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(player.run(role,sample))+"\n");
});
