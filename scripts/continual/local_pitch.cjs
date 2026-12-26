"use strict";
// CL1389. Replace only the observations supplied to the active pitch motor.
// The reference and incremental limits remain in the original actuators.
require("./cycle_actuator.cjs").install=()=>{};
const pitch=require("./lift_choice.cjs");
const original=pitch.choice;
let setup;
pitch.choice=(fit,h,ratio,speed,body,origin,u,v)=>{
  const offset=setup.center?[0,0,0]:origin;
  return original(fit,h,ratio,speed,setup.response,offset,u,v);
};
const player=require("./return_play.cjs");
function run(role,sample){
  if(role&&!role.pause){
    setup=role.local;
    if(!setup || setup.response.length!==3 || !setup.response.every(Number.isFinite))
      throw Error("Missing public arm estimate");
  }
  const out=player.run(role,sample);
  if(out.choice){
    out.choice.body=setup.response;
  }
  return out;
}
module.exports={run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
