"use strict";
// CL1232. Both skills see the same current arm state. Mix their bounded changes.
const player=require("./response_return.cjs");
const {Joint}=require("./joint_moments.cjs");
const receive=Joint.prototype.receipt;
const field=require("./movement_field.cjs");
const {step,limitWrite}=require("./execution_memory.cjs");
const {mu,variance}=require("../../artifacts/cl1232_response_blend/optics.json");

function fraction(ratio,mode){
  if(mode==="equal"||ratio==null)return .5;
  const d=(mu[1]-mu[0])*(ratio-(mu[0]+mu[1])/2)/variance;
  return 1/(1+Math.exp(d));
}

let mode,prior,lesson,learned,blend;
// Use the same player without installing the earlier all-or-nothing readout.
Joint.prototype.receipt=function(issued){
  const bank=this.learner,accept=bank.accept;
  const old=bank.sent.slice(1,4);
  const x=field.point(this.effect,old,this.angle,this.tracks.map(m=>m.inputs[0]),prior);
  if(!x)return receive.call(this,issued);
  const ratio=this.effect.ratio??prior;
  const alpha=fraction(ratio,mode);
  const change=field.increment(x,true);
  bank.accept=next=>{
    const a=limitWrite(old.map((v,i)=>v+step*change[i]),old);
    const b=next.slice(1,4);
    const u=limitWrite(a.map((v,i)=>b[i]+alpha*(v-b[i])),old);
    blend={x,change,alpha,b};
    this.tracks.forEach((m,i)=>{m.inputs[0]+=u[i]-next[i+1];next[i+1]=u[i];});
    accept.call(bank,next);
  };
  try{return receive.call(this,issued);}finally{bank.accept=accept;}
};

function run(role,sample){
  blend=null;
  if(role?.commands?.length){
    mode=role.blend;
    if(!["adapt","fresh","equal"].includes(mode))throw Error("Missing blend");
    lesson=null;
  }
  if(role && !role.pause){
    prior=mode==="fresh"?null:lesson;
    learned=false;
  }
  const out=player.run(role,sample);
  if(!learned && out.effect?.ratio!=null){
    learned=true;
    lesson=out.effect.ratio;
  }
  return {...out,blend};
}
module.exports={run,fraction};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
