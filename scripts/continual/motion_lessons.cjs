"use strict";
// CL1228. Offline teaching only. Preserve the command receipt chain.
const player=require("./response_return.cjs");
const {Joint}=require("./joint_moments.cjs");
const {step,limitWrite}=require("./execution_memory.cjs");
const {check}=require("./action_identity.cjs");
const receive=Joint.prototype.receipt;
let training,turn;
Joint.prototype.receipt=function(issued){
  const bank=this.learner,accept=bank.accept;
  const previous=bank.sent.slice(1,4);
  bank.accept=next=>{
    if(this.note && turn===null)turn=0;
    if(turn!==null && turn<training.length){
      const change=training[turn++]*step;
      const u=limitWrite(previous.map(x=>x+change),previous);
      this.tracks.forEach((m,i)=>{m.inputs[0]+=u[i]-next[i+1];next[i+1]=u[i];});
    }
    accept.call(bank,next);
  };
  try{return receive.call(this,issued);}finally{bank.accept=accept;}
};
function run(role,sample){
  if(role && !role.pause){
    training=role.training;turn=null;
    check(Array.isArray(training) && training.every(x=>Number.isInteger(x) && Math.abs(x)<=8),"Bad teaching data");
  }
  return player.run(role,sample);
}
module.exports={run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
