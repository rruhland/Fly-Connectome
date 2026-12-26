"use strict";
// CL1330. Single direct pitch update. No actuator order or physical labels.
require("./elbow_actuator.cjs").install();
const player=require("./compact_transfer.cjs");
const {Joint}=require("./joint_moments.cjs");
const {step,clamp,limitWrite}=require("./execution_memory.cjs");
const g=-require("../../artifacts/cl666_motion_frame/results.json").symmetric[0][3];
const mean=a=>(a[0]+a[1]+a[2])/3;

function change(w,h,ratio,incoming,body,origin,u,v){
  const p=mean(u),t=(h-4)/3,b=Math.tanh(1.8*t),r=(ratio-.57)/.1,f=(incoming-2)/.3;
  return u.map((x,i)=>{
    const a=clamp((body[i]-.45)/.32,-1.5,1.5);
    const z=[1,t,b,r,f,p/18,(x-p)/10,v[i]/8,a,a*b,a*t,origin[i]/18,origin[i]*b/18,r*b,f*b];
    const desired=z.reduce((s,y,j)=>s+w[j]*y,0);
    return clamp(Math.round(desired),Math.max(-8,v[i]-7),Math.min(8,v[i]+7));
  });
}

let w,mode,origin,body,initial,log;
function run(role,sample){
  log=null;
  if(role&&!role.pause)body=null;
  const out=player.run(role,sample);
  if(role&&!role.pause)origin=out.origin.slice(1,4).map(x=>x/step);
  if(role?.commands?.length){
    w=role.energy;
    mode=role.association;
    initial=null;
    if(w.length!==15||!w.every(Number.isFinite)||!["online","pooled","frozen"].includes(mode))
      throw Error("Invalid shared readout");
    const receive=Joint.prototype.receipt;
    Joint.prototype.receipt=function(issued){
      const e=this.effect,o=e.open;
      if(!o)return receive.call(this,issued);
      const h=(o.time-e.tick/60)*30+60*o.rise/o.ratio*(.57-o.ratio)/g;
      if(h<-.5)return receive.call(this,issued);
      const bank=this.learner,accept=bank.accept;
      const old=bank.sent.slice(1,4),u=old.map(x=>x/step),v=this.tracks.map(m=>m.inputs[0]/step);
      if(!body){
        body=this.tracks.map(m=>m.weights.slice(0,3).reduce((s,x)=>s+x,0));
        initial??=body.slice();
        if(mode==="pooled")body=Array(3).fill(mean(body));
        if(mode==="frozen")body=initial.slice();
      }
      bank.accept=next=>{
        const d=change(w,h,o.ratio,o.rise/o.ratio,body,origin,u,v);
        const target=limitWrite(old.map((x,i)=>x+step*d[i]),old);
        log={h,body,raw:next.slice(1,4),target};
        this.tracks.forEach((m,i)=>{m.inputs[0]+=target[i]-next[i+1];next[i+1]=target[i];});
        accept.call(bank,next);
      };
      try{return receive.call(this,issued);}finally{bank.accept=accept;}
    };
  }
  return sample?{...out,energy:log}:out;
}
module.exports={change,run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
