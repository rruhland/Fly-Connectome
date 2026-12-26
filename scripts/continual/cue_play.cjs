"use strict";
// CL1236. Predict future camera revisions from current observations.
const player=require("./response_blend.cjs");
const {Joint}=require("./joint_moments.cjs");
const {step,quantize,clamp}=require("./execution_memory.cjs");
const fit=require("../../artifacts/cl1235_cue_lessons/fit.json");
const dot=(x,y)=>x.reduce((v,a,i)=>v+a*y[i],0);
const mean=a=>a.reduce((v,x)=>v+x,0)/a.length;
const diff=a=>a.slice(1).map((x,i)=>(x-a[i])/6);
const receive=Joint.prototype.receipt;

class Memory {
  constructor(mode){
    const p=mode==="compact"?fit.optical:fit.motor;
    this.w=p.w.slice();
    this.P=p.inverse.map(row=>row.slice());
    this.update=mode==="continual";
    this.seen=0;
  }
  learn(x,y){
    if(!this.update)return;
    const g=this.P.map(row=>dot(row,x));
    const d=1+dot(x,g),error=y-dot(this.w,x);
    for(let i=0;i<g.length;i++){
      this.w[i]+=error*g[i]/d;
      for(let j=0;j<g.length;j++)this.P[i][j]-=g[i]*g[j]/d;
    }
    this.seen++;
  }
  predict(x){return clamp(dot(this.w,x.slice(0,this.w.length)),-65,65);}
}

let memory,origin,angles,commands,pending,last,now,revision;
function features(e,angle){
  const c=e.cue,q=angles.slice(-5).concat(origin+mean(angle.map(quantize))/step);
  const u=commands.slice(-6);
  if(q.length!==6||u.length!==6)throw Error("Missing motor history");
  return [1,(c.rise-1.4)/.35,(c.speed-.15)/.12,(c.ratio-.70)/.1,
          ((c.at-e.last.time)*30-1)/.5,Number(e.count>1),origin/16,(q.at(-1)-origin)/12,
          (u.at(-1)-q.at(-1))/10,...diff(q),...diff(u)];
}
Joint.prototype.receipt=function(issued){
  const e=this.effect;
  if(!e.cue)return receive.call(this,issued);
  let entry=pending.get(e.count);
  if(!entry){
    const x=features(e,this.angle);
    entry={x,expected:e.cue.time,ms:memory.predict(x),seen:memory.seen};
    pending.set(e.count,entry);
    now=entry;
  }
  if(e.count<2)return receive.call(this,issued);
  const base=this.readout;
  this.readout=(weights,history,angle,h,...args)=>{
    const timed=Math.max(.1,h+entry.ms*.030);
    return {...base(weights,history,angle,timed,...args),timed};
  };
  try{return receive.call(this,issued);}finally{this.readout=base;}
};

function run(role,sample){
  now=revision=null;
  if(role?.commands?.length){
    if(!["continual","retained","compact"].includes(role.clockFit))throw Error("Missing clock fit");
    memory=new Memory(role.clockFit);
  }
  if(role && !role.pause){
    pending=new Map();
    last=null;
    angles=[];
    commands=[];
  }
  const out=player.run(role,sample);
  if(role && !role.pause)origin=mean(out.origin.slice(1,4))/step;
  if(out.effect){
    const e=out.effect;
    if(e.label && pending.has(e.n-2)){
      const entry=pending.get(e.n-2);
      revision=clamp((last-entry.expected)*1000,-100,100);
      memory.learn(entry.x,revision);
      pending.delete(e.n-2);
    }
    last=e.request?.time;
    angles.push(mean(out.encoder)/step);
    commands.push(mean(out.issued.slice(1,4))/step);
    return {...out,example:now,revision};
  }
  return out;
}
module.exports={run,Memory};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
