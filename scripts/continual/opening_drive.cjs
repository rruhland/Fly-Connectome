"use strict";
// CL1177. Use the motor's own falling-ball estimate before the first deadline.
const {Joint}=require("./joint_moments.cjs");
const player=require("./remount_play.cjs");
const receipt=Joint.prototype.receipt;
Joint.prototype.receipt=function(issued) {
  const e=this.effect;
  const horizon=e.count===0 && e.last && e.open?(e.last.time-e.tick/60)*30:0;
  if(!(horizon>0))return receipt.call(this,issued);
  const drive=this.readout;
  const effort=e.last.effort;
  this.readout=(w,history,angle,h,pitch,speed)=>({
    ...drive(w,history,angle,horizon,pitch,effort),h:horizon,speed:effort,falling:true
  });
  try{return receipt.call(this,issued);}
  finally{this.readout=drive;}
};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(player.run(role,sample))+"\n");
});
