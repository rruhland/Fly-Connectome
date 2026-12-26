"use strict";
// CL1442. Renew the flight input to the existing learned joint readout.
const original=require("./next_flight.cjs");
const {Joint}=require("./joint_moments.cjs");
const {step,clamp,limitWrite}=require("./execution_memory.cjs");
const w=require("../../artifacts/cl1398_gradual_drive/fit.json").w;
const actor={w:[0,0,0,0,0,0],motor:{one:w,pair:w}};
let seen,revision,drive,body,log;
function renew(e) {
  if(e.count<2||!e.last)return;
  const h=30*(e.last.time-e.tick/60);
  const p=clamp(-e.last.incoming*(60/9.81),3,12);
  if(h<=0)seen=e.count;
  if(!seen)return;
  return {h:h+(seen===e.count?p:0),p,seen};
}
function reuse({h},ratio,speed,body,u,v,drive) {
  const w=drive.w;
  const d=h>=-10?original.choice(actor,h,ratio,speed,body,[0,0,0],u,v).d:[0,0,0];
  const z=w[0]+w[1]*h+w[2]*clamp((ratio-.61)/.09,-2,2)+w[3]*(speed-2.1)/.35+
          w[4]*clamp((drive.prior-.62)/.11,-1,1);
  const a=1/(1+Math.exp(-clamp(z,-35,35)));
  const mean=(u[0]+u[1]+u[2])/3;
  return u.map((x,i)=>{
    const back=-w[5]*x+w[6]*v[i]-w[7]*mean;
    return clamp(Math.round(a*d[i]+(1-a)*back),Math.max(-8,v[i]-4),Math.min(8,v[i]+4));
  });
}
function run(role,sample,readout=reuse){
  log=null;
  if(role&&!role.pause){
    seen=0;revision=null;
    drive=role.returnMotor;
    body=role.local?.response;
  }
  const out=original.run(role,sample);
  if(role?.commands?.length){
    const receipt=Joint.prototype.receipt;
    Joint.prototype.receipt=function(issued){
      const e=this.effect;
      if(!e.open)return receipt.call(this,issued);
      if(!revision&&e.count===1&&e.last&&e.ratio!=null)revision=e.ratio;
      const clock=renew(e);
      if(!clock)return receipt.call(this,issued);
      const bank=this.learner,accept=bank.accept;
      const old=bank.sent.slice(1,4),u=old.map(x=>x/step),v=this.tracks.map(m=>m.inputs[0]/step);
      const delta=readout(clock,revision??.55,e.open.rise/e.open.ratio,body,u,v,drive);
      bank.accept=next=>{
        const target=limitWrite(old.map((x,i)=>x+step*delta[i]),old);
        log={...clock,target};
        this.tracks.forEach((m,i)=>{m.inputs[0]+=target[i]-next[i+1];next[i+1]=target[i];});
        accept.call(bank,next);
      };
      try{return receipt.call(this,issued);}finally{bank.accept=accept;}
    };
  }
  return log?{...out,renewed:log}:out;
}
function serve(readout){
  require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
    const {role,sample}=JSON.parse(line);
    process.stdout.write(JSON.stringify(run(role,sample,readout))+"\n");
  });
}
module.exports={serve,reuse,run};
if(require.main===module)serve(reuse);
