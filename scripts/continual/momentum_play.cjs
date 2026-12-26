"use strict";
// CL1319. The changing command history is always the history of actual receipts.
const player=require("./sliding_skill.cjs");
const {Joint}=require("./joint_moments.cjs");
const {step,clamp,limitWrite}=require("./execution_memory.cjs");

function delta(w,h,ratio,response,u,v){
  const basis=Array.from({length:9},(_,j)=>Math.exp(-.5*((h+6-2*j)/1.6)**2));
  const read=k=>basis.reduce((s,x,j)=>s+x*w[j+k],0);
  const mean=(u[0]+u[1]+u[2])/3;
  const common=read(0)+read(9)*(ratio-.6)/.12;
  const body=read(18);
  return u.map((p,i)=>{
    const axis=clamp((response[i]-.45)/.32,-1.5,1.5);
    const y=common+axis*body+w[27]*p/24+w[28]*v[i]/8+w[29]*(p-mean)/12;
    return clamp(Math.round(y),Math.max(-8,v[i]-8),Math.min(8,v[i]+8));
  });
}

let response,weights,log;
function run(role,sample){
  log=null;
  if(role && !role.pause)response=null;
  const out=player.run(role,sample);
  if(role?.commands?.length){
    weights=role.momentum;
    if(weights.length!==30 || !weights.every(Number.isFinite))throw Error("Missing motor");
    const receive=Joint.prototype.receipt;
    Joint.prototype.receipt=function(issued){
      const e=this.effect,o=e.open;
      if(!o||o.ratio<=.58)return receive.call(this,issued);
      const h=(o.time-e.tick/60)*30;
      const bank=this.learner,accept=bank.accept;
      const old=bank.sent.slice(1,4),u=old.map(x=>x/step),v=this.tracks.map(m=>m.inputs[0]/step);
      response??=this.tracks.map(m=>m.weights.slice(0,3).reduce((a,b)=>a+b,0));
      const alpha=e.count?0:clamp((o.ratio-.58)/.06,0,1);
      bank.accept=next=>{
        const raw=next.slice(1,4);
        const d=delta(weights,h,o.ratio,response,u,v);
        const wanted=raw.map((x,i)=>x+alpha*((u[i]+d[i])*step-x));
        const target=limitWrite(wanted,old).map((x,i)=>old[i]+step*clamp(x/step-u[i],v[i]-8,v[i]+8));
        log={raw,alpha,response,target};
        this.tracks.forEach((m,i)=>{m.inputs[0]+=target[i]-raw[i];next[i+1]=target[i];});
        accept.call(bank,next);
      };
      try{return receive.call(this,issued);}finally{bank.accept=accept;}
    };
  }
  return sample?{...out,momentum:log}:out;
}
module.exports={run,delta};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
