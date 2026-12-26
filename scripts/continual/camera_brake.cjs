"use strict";
// CL1613. Only current delivered samples determine the remaining camera age.
const original=require("./stopping_play.cjs");
const {Joint}=require("./joint_moments.cjs");
const {clamp,step}=require("./execution_memory.cjs");
const imminent=age=>age>.120-1/30;
let last=-Infinity,log=null;
function run(role,sample){
  log=null;
  if(role&&!role.pause) last=-Infinity;
  if(sample) for(const item of (sample.obs??sample).samples) if(item) last=item.t;
  const out=original.run(role,sample);
  if(role?.commands?.length){
    const receipt=Joint.prototype.receipt;
    Joint.prototype.receipt=function(issued){
      const e=this.effect;
      if(!e.open)return receipt.call(this,issued);
      const bank=this.learner,accept=bank.accept,old=bank.sent.slice(1,4);
      const age=e.tick/60-last;
      if(!(age>=-1e-8 && age<=.12000001))throw Error("Vision validity mismatch");
      bank.accept=next=>{
        const raw=next.slice(1,4);
        const adjusted=raw.map((y,i)=>imminent(age)?old[i]+step*clamp((y-old[i])/step,-4,4):y);
        log={raw,adjusted,age};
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
module.exports={run,imminent};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
