"use strict";
// CL1715. Only the environment reads the actuator schedule.
const simulator=require("./plant_switch.cjs");
simulator.install(JSON.parse(process.env.CL1709_PLANT));
const Module=require("node:module"), load=Module.prototype.require;
const {step}=require("./execution_memory.cjs");
let current, actor;
function posterior(logs){
  const high=Math.max(...logs),p=logs.map(x=>Math.exp(x-high));
  const den=p.reduce((s,x)=>s+x,0);
  return p.map(x=>x/den);
}
function score(obs,q){
  if(!obs.last)return 0;
  const x=[0,1,2].map(j=>obs.u.slice(0,8).map((u,k)=>u[j]-obs.u[k+1][j]));
  if(!x.some(v=>v.some(Boolean)))return 0;
  const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
  const error=x.map((v,j)=>(q[j]-obs.last[j]-dot(v,obs.read(j)))/step);
  const a=x.map((v,i)=>x.map((u,j)=>Number(i===j)+dot(v,obs.P.slice(i*8,i*8+8)
                .map(row=>dot(u,row.slice(j*8,j*8+8))))));
  // Cholesky solve for the three simultaneous encoder readings.
  let length=0, logdet=0;
  for(let i=0;i<3;i++){
    for(let j=0;j<=i;j++){
      for(let k=0;k<j;k++)a[i][j]-=a[i][k]*a[j][k];
      if(j<i){
        a[i][j]/=a[j][j];
        error[i]-=a[i][j]*error[j];
      }
    }
    logdet+=Math.log(a[i][i]);
    a[i][i]=Math.sqrt(a[i][i]);
    error[i]/=a[i][i];
    length+=error[i]*error[i];
  }
  return -.5*(logdet+7*Math.log1p(length/4));
}

class Bank {
  constructor(Observer,initial){
    this.Observer=Observer;
    this.initial=initial;
    this.saved=[];
    this.limit=process.env.CL1715_ROLE==="recent"?1:8;
    current=this;
  }
  reset(){
    if(this.active){
      const j=this.logs.indexOf(Math.max(...this.logs));
      if(j<this.saved.length)this.saved.splice(j,1);
      this.saved.push({mean:this.items[j].w,P:this.items[j].P});
      this.saved=this.saved.slice(-this.limit);
    }
    const n=this.saved.length;
    this.items=[...this.saved,this.initial].map(a=>new this.Observer(a,false));
    this.logs=this.items.map((_,i)=>n?Math.log(i===n-1?.9:.1/n):0);
    this.active=false;
    this.prob=posterior(this.logs);
  }
  prepare(rows){
    if(this.active || rows.length!==60)throw Error("Bad preparation");
    if(process.env.CL1715_ROLE==="blind")return;
    for(const [q,u] of rows){
      this.observe(q);
      this.accept(u);
    }
    this.items.forEach(m=>m.reset());
    this.active=false;
  }
  observe(q){
    this.active=true;
    this.items.forEach((m,i)=>{
      this.logs[i]+=score(m,q);
      m.observe(q);
    });
    this.prob=posterior(this.logs);
  }
  accept(u){this.items.forEach(m=>m.accept(u));}
  read(j){
    const samples=this.items.map(m=>m.read(j));
    return samples[0].map((_,k)=>samples.reduce((s,w,i)=>s+this.prob[i]*w[k],0));
  }
}
Module.prototype.require=function(name){
  const value=load.call(this,name);
  if(name!=="./position_response.cjs"||!this.filename.endsWith("/stopping_play.cjs"))return value;
  return {...value,Observer:class extends Bank{
    constructor(initial){super(value.Observer,initial);}
  }};
};
try{actor=require("./shared_opening.cjs");}
finally{Module.prototype.require=load;}
function run(role,sample){
  if(sample?.prepared){
    current.prepare(sample.prepared);
    delete sample.prepared;
  }
  const out=actor.run(role,sample);
  return sample&&out.started?{...out,assignment:current.prob}:out;
}
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
