"use strict";
// CL1640. A paired position can be available before a new velocity.
// Do not create a sample or change any permission or expiry.
const original=require("./stopping_play.cjs");
const {Joint}=require("./joint_moments.cjs");
const {clamp,step}=require("./execution_memory.cjs");
let last,log,pair;
function run(role,sample){
  log=null;
  if(role&&!role.pause)last=-Infinity;
  if(sample){
    const obs=sample.obs??sample;
    for(const item of obs.samples)if(item)last=item.t;
    pair=obs.pairNow;
    if(typeof pair!=="boolean")throw Error("Missing current observation");
  }
  const out=original.run(role,sample);
  if(role?.commands?.length){
    const receipt=Joint.prototype.receipt;
    Joint.prototype.receipt=function(issued){
      if(!this.effect.open)return receipt.call(this,issued);
      const bank=this.learner,accept=bank.accept,old=bank.sent.slice(1,4);
      const age=this.effect.tick/60-last;
      if(!(age>=-1e-8 && age<=.12000001))throw Error("Vision validity mismatch");
      bank.accept=next=>{
        const raw=next.slice(1,4);
        const limited=age>.120-1/30;
        const adjusted=raw.map((y,i)=>limited&&!pair?old[i]+step*clamp((y-old[i])/step,-4,4):y);
        log={raw,adjusted,age,pair};
        this.tracks.forEach((m,i)=>{m.inputs[0]+=adjusted[i]-raw[i];next[i+1]=adjusted[i];});
        accept.call(bank,next);
      };
      try{return receipt.call(this,issued);}finally{bank.accept=accept;}
    };
  }
  if(log){
    out.braking.adjusted=log.adjusted;
    out.visionBound=log;
  }
  return out;
}
module.exports={run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
