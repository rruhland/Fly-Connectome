"use strict";
// CL1229. Only isolated examples enter play. Units are encoder counts.
const player=require("./response_return.cjs");
const {Joint}=require("./joint_moments.cjs");
const {step,quantize,limitWrite}=require("./execution_memory.cjs");
const examples=require("../../artifacts/cl1228_motion_lessons/examples.json");
const receive=Joint.prototype.receipt;
const mean=a=>a.reduce((x,y)=>x+y,0)/a.length;
const initial=.6591383105664117;

function increment(x,weighted){
  const scores=[];
  let best=-Infinity;
  for(const [z,y,w] of examples){
    if(z[0]!==x[0])continue;
    let d=0;
    for(let i=1;i<x.length;i++)d+=(x[i]-z[i])**2;
    const s=-d/(2*.70**2);
    best=Math.max(best,s);
    scores.push([s,y,weighted?w:1]);
  }
  const change=[0,0,0];
  let den=0;
  for(const [s,y,w] of scores){
    const a=Math.exp(s-best)*w;
    den+=a;
    for(let i=0;i<3;i++)change[i]+=a*y[i];
  }
  if(!(den>0))throw Error("Missing examples");
  return change.map(x=>x/den);
}
function point(e,old,q,delta,prior){
  const cue=e.count?(e.cue??e.last):e.open;
  const contact=e.count?e.count+1+Number(!!e.cue):2;
  if(!cue||contact>3)return null;
  const h=(cue.time-e.tick/60)*30;
  if(h < -1.5)return null;
  const v=cue.rise??-cue.incoming;
  const law=e.ratio??prior??initial;
  return [contact,h/1.5,mean(old)/step/14,mean(old.map((x,i)=>x-quantize(q[i])))/step/10,
          mean(delta)/step/8,(v-1.4)/.35,(law-initial)/.09];
}

let mode,lessons,learned,prior,field;
Joint.prototype.receipt=function(issued){
  const bank=this.learner,accept=bank.accept;
  const previous=bank.sent.slice(1,4);
  const x=point(this.effect,previous,this.angle,this.tracks.map(m=>m.inputs[0]),prior);
  bank.accept=next=>{
    if(x){
      const change=increment(x,mode!=="unweighted");
      field={x,change};
      const u=limitWrite(previous.map((v,i)=>v+step*change[i]),previous);
      this.tracks.forEach((m,i)=>{m.inputs[0]+=u[i]-next[i+1];next[i+1]=u[i];});
    }
    accept.call(bank,next);
  };
  try{return receive.call(this,issued);}finally{bank.accept=accept;}
};
function run(role,sample){
  field=null;
  if(role?.commands?.length){
    mode=role.modeField;
    if(!["recent","pooled","static","unweighted"].includes(mode))throw Error("Missing mode");
    lessons=[];
  }
  if(role && !role.pause){
    prior=!lessons.length||mode==="static"?null:mode==="pooled"?mean(lessons):lessons.at(-1);
    learned=false;
  }
  const out=player.run(role,sample);
  if(!learned && out.effect?.ratio!=null){
    learned=true;
    lessons.push(out.effect.ratio);
  }
  return {...out,field};
}
module.exports={run,point,increment};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
