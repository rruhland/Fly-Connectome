"use strict";
// CL1231. Reuse the first two learned approaches and the actual receipt chain.
const player=require("./movement_field.cjs");
const {Joint}=require("./joint_moments.cjs");
const {step,limitWrite}=require("./execution_memory.cjs");
const examples=require("../../artifacts/cl1231_after_motion/examples.json");
const receive=Joint.prototype.receipt;

function increment(x,mode){
  if(mode==="repeat")return player.increment([3,...x.slice(1)],true);
  if(mode==="coast")return [0,0,0];
  if(mode!=="follow")throw Error("Missing approach mode");
  const scores=examples.map(([z])=>-z.reduce((sum,v,i)=>sum+(v-x[i])**2,0)/(2*.70**2));
  const best=Math.max(...scores);
  let total=0;
  const y=[0,0,0];
  examples.forEach(([,a,w],i)=>{
    const k=w*Math.exp(scores[i]-best);
    total+=k;
    a.forEach((v,j)=>y[j]+=k*v);
  });
  if(!(total>0))throw Error("Missing approach examples");
  return y.map(v=>v/total);
}

let mode,lesson,prior,learned,after;
Joint.prototype.receipt=function(issued){
  const e=this.effect;
  if(e.count+1+Number(!!e.cue)!==4)return receive.call(this,issued);
  const bank=this.learner,accept=bank.accept;
  const old=bank.sent.slice(1,4);
  const proxy={count:e.count-1,cue:e.cue,last:e.last,tick:e.tick,ratio:e.ratio};
  const x=player.point(proxy,old,this.angle,this.tracks.map(m=>m.inputs[0]),prior);
  if(!x)return receive.call(this,issued);
  x[0]=4;
  const change=increment(x,mode);
  after={x,change};
  bank.accept=next=>{
    const u=limitWrite(old.map((v,i)=>v+step*change[i]),old);
    this.tracks.forEach((m,i)=>{m.inputs[0]+=u[i]-next[i+1];next[i+1]=u[i];});
    accept.call(bank,next);
  };
  try{return receive.call(this,issued);}finally{bank.accept=accept;}
};
function run(role,sample){
  after=null;
  if(role?.commands?.length){
    mode=role.after;
    lesson=null;
  }
  if(role && !role.pause){
    prior=lesson;
    learned=false;
  }
  const out=player.run(role,sample);
  if(!learned && out.effect?.ratio!=null){
    learned=true;
    lesson=out.effect.ratio;
  }
  return {...out,after};
}
module.exports={increment,run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
