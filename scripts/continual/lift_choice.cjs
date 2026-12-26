"use strict";
// CL1335. One bounded increment per pitch joint and per exchange.
require("./elbow_actuator.cjs").install();
const player=require("./compact_transfer.cjs");
const {Joint}=require("./joint_moments.cjs");
const {step,clamp,limitWrite}=require("./execution_memory.cjs");
const g=-require("../../artifacts/cl666_motion_frame/results.json").symmetric[0][3];

function choice(fit,h,ratio,incoming,body,origin,u,v){
  const a=clamp((ratio-.61)/.09,-2,2),f=clamp((incoming-2.1)/.35,-2,2),t=Math.tanh(h/3);
  const x=[1,a,f,t,a*t,f*t];
  const alpha=1/(1+Math.exp(-clamp(x.reduce((s,y,j)=>s+y*fit.w[j],0),-35,35)));
  const b=Array.from({length:10},(_,j)=>Math.exp(-.5*((2*j-9-h)/1.75)**2));
  const p=(u[0]+u[1]+u[2])/3;
  function change(w){
    const sum=k=>b.reduce((s,y,j)=>s+w[k+j]*y,0);
    const z=sum(0)+a*sum(10)+f*sum(20),c=sum(30);
    return u.map((y,i)=>{
      const r=clamp((body[i]-.45)/.32,-1.5,1.5);
      const d=z+r*c+w[40]*p/18+w[41]*(y-p)/12+w[42]*v[i]/8+w[43]*origin[i]/18;
      return clamp(Math.round(d),Math.max(-8,v[i]-7),Math.min(8,v[i]+7));
    });
  }
  const l=change(fit.motor.one),r=change(fit.motor.pair);
  return {alpha,d:l.map((y,i)=>Math.round(y+alpha*(r[i]-y)))};
}

let fit,mode,origin,body,revision,log;
function run(role,sample){
  log=null;
  if(role&&!role.pause)body=revision=null;
  const out=player.run(role,sample);
  if(role&&!role.pause)origin=out.origin.slice(1,4).map(x=>x/step);
  if(role?.commands?.length){
    fit=role.choice;
    mode=role.association;
    if(!["online","fixed"].includes(mode)||fit.w.length!==6||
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
      const ratio=revision?.ratio??(mode==="fixed" ? .55 : o.ratio);
      const time=revision?.time??(o.time+2*incoming*(ratio-o.ratio)/g);
      const h=30*(time-e.tick/60);
      const bank=this.learner,accept=bank.accept;
      const old=bank.sent.slice(1,4),u=old.map(x=>x/step),v=this.tracks.map(m=>m.inputs[0]/step);
      body??=this.tracks.map(m=>m.weights.slice(0,3).reduce((s,x)=>s+x,0));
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
