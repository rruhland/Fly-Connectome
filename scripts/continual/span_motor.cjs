"use strict";
// CL1362. Simulation. Use the measured range only at the learned readout.
require("./elbow_actuator.cjs").install();
require("./cycle_actuator.cjs").install=()=>{};
const motor=require("./lift_choice.cjs");
const direct=motor.choice;
let past,bounds;
function project(d,v,p,r){
  return d.map((z,i)=>{
    const sum=v[i]+p[i];
    const lo=Math.max(r[0][i]-sum,v[i]-9<r[0][i]?-7:-8);
    const hi=Math.min(r[1][i]-sum,v[i]+9>r[1][i]?7:8);
    if(lo>hi)throw Error("Inconsistent range");
    return Math.min(hi,Math.max(lo,z));
  });
}
motor.choice=function(fit,h,ratio,speed,body,origin,u,v){
  const {alpha,d}=direct(fit,h,ratio,speed,body,origin,u,v);
  const move=bounds?project(d,v,past,bounds):d;
  past=v;
  return {alpha,d:move};
};
const player=require("./changing_arm.cjs");
function run(role,sample){
  if(role?.commands?.length)bounds=role.span;
  if(role&&!role.pause)past=[0,0,0];
  return player.run(role,sample);
}
module.exports={project,run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
