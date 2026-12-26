"use strict";
// CL1190. Hold the last reference while inspecting framing. Keep the physical
// plant and observer running. No play observations enter the controller here.
const player=require("./mixed_install.cjs");
const {Observer}=require("./position_response.cjs");
const observe=Observer.prototype.observe;
let initial=false;
Observer.prototype.observe=function(q,update){
  return observe.call(this,q,initial || update);
};
function run(role,sample) {
  if(role?.commands?.length)initial=true;
  const out=player.run(role,sample);
  if(out.opening && !Number.isFinite(out.opening.ratio))throw Error("Missing learned optical response");
  if(!role || role.pause)return out;
  const hold=[];
  if(role.preview)for(let i=0;i<3;i++){
    hold.push(...player.run({pause:true,commands:[]},null).idle);
  }
  initial=false;
  return {...out,hold};
}
module.exports={run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
