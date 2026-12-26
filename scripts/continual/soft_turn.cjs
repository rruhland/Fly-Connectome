"use strict";
// CL1310. Causal acceleration limit in the joint command feedback path.
const player=require("./sliding_skill.cjs");
const {Joint}=require("./joint_moments.cjs");
const {step,clamp}=require("./execution_memory.cjs");

function soften(before,speed,proposal) {
  // At most eight counts of change in velocity. Zero lies in every
  // interval, so the adjustment can only reduce the requested movement.
  return proposal.map((x,i)=>before[i]+clamp(x-before[i],speed[i]-8*step,speed[i]+8*step));
}

let turn;
function run(role,sample) {
  turn=null;
  const out=player.run(role,sample);
  if(role?.commands?.length){
    const receive=Joint.prototype.receipt;
    Joint.prototype.receipt=function(issued){
      const bank=this.learner,accept=bank.accept;
      const old=bank.sent.slice(1,4),speed=this.tracks.map(m=>m.inputs[0]);
      bank.accept=next=>{
        const raw=next.slice(1,4);
        const bounded=soften(old,speed,raw);
        if(raw.some((x,i)=>x!==bounded[i]))turn={raw,bounded};
        this.tracks.forEach((m,i)=>{
          m.inputs[0]+=bounded[i]-raw[i];
          next[i+1]=bounded[i];
        });
        accept.call(bank,next);
      };
      try{return receive.call(this,issued);}finally{bank.accept=accept;}
    };
  }
  return sample?{...out,turn}:out;
}
module.exports={run,soften};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
