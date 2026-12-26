"use strict";
// CL1295. Simulation player. Changes one bounded motor receipt at a time.
require("./elbow_actuator.cjs").install();
const player=require("./compact_transfer.cjs");
const {Joint}=require("./joint_moments.cjs");
const {step,clamp,limitWrite}=require("./execution_memory.cjs");
const mean=a=>(a[0]+a[1]+a[2])/3;
function change(w,h,o,u,v,b){
  const x=[1,Math.tanh((h-4)/2),(h-4)/4,(o.ratio-.52)/.06,mean(u)/20,mean(v)/8];
  const alpha=clamp((.64-o.ratio)/.06,0,1);
  return u.map((p,i)=>{
    const desired=x.reduce((s,z,j)=>s+z*w[j][i],0);
    const speed=clamp(Math.round(desired),Math.max(-8,v[i]-7),Math.min(8,v[i]+7));
    const next=clamp(p+speed,-34,34);
    return b[i]+alpha*(next*step-b[i]);
  });
}
let weights;
function run(role,sample){
  const out=player.run(role,sample);
  if(role?.commands?.length){
    weights=role.weightsShort;
    const receive=Joint.prototype.receipt;
    Joint.prototype.receipt=function(issued){
      const bank=this.learner,accept=bank.accept;
      const e=this.effect,o=e.open,h=o?(o.time-e.tick/60)*30:null;
      if(!o||o.ratio>=.64||h<-.5)return receive.call(this,issued);
      const old=bank.sent.slice(1,4),u=old.map(x=>x/step),v=this.tracks.map(m=>m.inputs[0]/step);
      bank.accept=next=>{
        const b=next.slice(1,4);
        const a=limitWrite(change(weights,h,o,u,v,b),old);
        this.tracks.forEach((m,i)=>{m.inputs[0]+=a[i]-b[i];next[i+1]=a[i];});
        accept.call(bank,next);
      };
      try{return receive.call(this,issued);}finally{bank.accept=accept;}
    };
  }
  return out;
}
module.exports={change,run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
