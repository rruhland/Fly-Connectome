"use strict";
// CL1325. Simulation only. One pitch increment from flight and joint feedback.
const player=require("./sliding_skill.cjs");
const {Joint}=require("./joint_moments.cjs");
const {step,clamp,limitWrite}=require("./execution_memory.cjs");
const mean=x=>(x[0]+x[1]+x[2])/3;
function change(w,h,prior,u,v){
  const a=(prior-.65)/.10;
  let y=w[16]*mean(u)/20+w[17]*mean(v)/8;
  for(let j=0;j<8;j++){
    y+=(w[j]+a*w[8+j])*Math.exp(-.5*((h+10-2*j)/1.7)**2);
  }
  return u.map((x,i)=>{
    const d=y+w[18]*(x-mean(u))/8+w[19]*(v[i]-mean(v))/5+w[20+i];
    return clamp(Math.round(d),Math.max(-8,v[i]-7),Math.min(8,v[i]+7));
  });
}
let w,mode,state,log;
function run(role,sample){
  log=null;
  if(role&&!role.pause)state=null;
  const out=player.run(role,sample);
  if(role?.commands?.length){
    w=role.relay;
    mode=role.association;
    if(w.length!==23||!w.every(Number.isFinite)||!["current","prior"].includes(mode))throw Error("Missing motor");
    const receive=Joint.prototype.receipt;
    Joint.prototype.receipt=function(issued){
      const e=this.effect;
      if(!state&&e.open&&e.count===1&&e.last&&e.ratio!=null){
        const prior=e.open.ratio;
        state={prior,time:e.last.time,active:(mode==="current"?e.ratio:prior)>.65};
      }
      if(!state?.active)return receive.call(this,issued);
      const bank=this.learner,accept=bank.accept;
      const h=(state.time-e.tick/60)*30;
      const old=bank.sent.slice(1,4),u=old.map(x=>x/step),v=this.tracks.map(m=>m.inputs[0]/step);
      bank.accept=next=>{
        const raw=next.slice(1,4);
        const d=h>=-9?change(w,h,state.prior,u,v):raw.map((x,i)=>clamp(x/step-u[i],v[i]-8,v[i]+8));
        const target=limitWrite(old.map((x,i)=>x+step*d[i]),old);
        log={h,raw,target};
        this.tracks.forEach((m,i)=>{m.inputs[0]+=target[i]-raw[i];next[i+1]=target[i];});
        accept.call(bank,next);
      };
      try{return receive.call(this,issued);}finally{bank.accept=accept;}
    };
  }
  return sample?{...out,relay:log}:out;
}
module.exports={change,run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
