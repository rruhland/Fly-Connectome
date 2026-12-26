"use strict";
// CL1336. Use the cycling actuator for every condition in this simulation.
// Both imported policies normally install the same single elbow replacement.
require("./elbow_actuator.cjs").install=()=>{};
require("./cycle_actuator.cjs").install();
const {choice}=require("./lift_choice.cjs");
const standard=require("./sliding_skill.cjs");
const player=require("./compact_transfer.cjs");
const {Joint}=require("./joint_moments.cjs");
const {step,clamp,limitWrite}=require("./execution_memory.cjs");
const g=-require("../../artifacts/cl666_motion_frame/results.json").symmetric[0][3];
let initial;
let fit,mode,origin,body,revision,log;
function run(role,sample){
  if(role?.commands?.length)mode=role.association;
  if(mode==="original")return standard.run(role,sample);
  log=null;
  if(role&&!role.pause)body=revision=null;
  const out=player.run(role,sample);
  if(role&&!role.pause)origin=out.origin.slice(1,4).map(x=>x/step);
  if(role?.commands?.length){
    fit=role.choice;
    initial=null;
    if(!["online","initial"].includes(mode)||fit.w.length!==6||
       [fit.motor.one,fit.motor.pair].some(w=>w.length!==44)||
       ![...fit.w,...fit.motor.one,...fit.motor.pair].every(Number.isFinite))
      throw Error("Invalid motor");
    const receive=Joint.prototype.receipt;
    Joint.prototype.receipt=function(issued){
      const e=this.effect,o=e.open;
      if(!o)return receive.call(this,issued);
      const incoming=o.rise/o.ratio;
      if(!revision&&e.count===1&&e.last&&e.ratio!=null)
        revision={time:e.last.time,ratio:e.ratio};
      const ratio=revision?.ratio??.55;
      const time=revision?.time??(o.time+2*incoming*(ratio-o.ratio)/g);
      const h=30*(time-e.tick/60);
      const bank=this.learner,accept=bank.accept;
      const old=bank.sent.slice(1,4),u=old.map(x=>x/step),v=this.tracks.map(m=>m.inputs[0]/step);
      body??=this.tracks.map(m=>m.weights.slice(0,3).reduce((s,x)=>s+x,0));
      initial??=body.slice();
      if(mode==="initial")body=initial;
      bank.accept=next=>{
        const raw=next.slice(1,4);
        const {alpha,d}=h>=-10?choice(fit,h,ratio,incoming,body,origin,u,v):
          {alpha:null,d:raw.map((y,i)=>clamp(y/step-u[i],v[i]-8,v[i]+8))};
        const target=limitWrite(old.map((x,i)=>x+step*d[i]),old);
        log={h,ratio,alpha,body,raw,target};
        this.tracks.forEach((m,i)=>{m.inputs[0]+=target[i]-raw[i];next[i+1]=target[i];});
        accept.call(bank,next);
      };
      try{return receive.call(this,issued);}finally{bank.accept=accept;}
    };
  }
  return sample?{...out,choice:log}:out;
}
module.exports={choice,run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
