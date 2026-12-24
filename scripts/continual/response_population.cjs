"use strict";
// CL770. Per-axis response distribution from ordinary sensorimotor episodes.
// No body identity, time-to-contact, release or apparatus data enter the fit.
const {readFileSync}=require("node:fs");
const {arr,dot,add,scale,minus,check}=require("./action_identity.cjs");
const {step}=require("./execution_memory.cjs");
const width=8;
const eyes=value=>arr(width,i=>arr(width,j=>i===j?value:0));
const base=[0,.25,.5,.25,0,0,0,0];
const fresh=()=>({w:base,P:eyes(4)});
const copy=x=>JSON.parse(JSON.stringify(x));
const roles=["carry","table","fixed","iso","rotate","cold","reset","zero"];

function update(model,x,y) {
  const {w,P}=model;
  const a=P.map(v=>dot(v,x));
  const k=scale(a,1/(1+dot(x,a)));
  model.w=add(w,k,y-dot(w,x));
  model.P=P.map((v,i)=>add(v,a,-k[i]));
}

function merge(prior,fit) {
  if(!prior) return {...fit,n:1};
  const n=prior.n+1;
  const diff=minus(fit.w,prior.w);
  const P=prior.P.map((v,i)=>add(add(v,minus(fit.P[i],v),1/n),
    diff,(n-1)/(n*n)*diff[i]/(step*step)));
  return {n,w:add(prior.w,diff,1/n),P};
}

function start(role,axis,prior) {
  if(!prior || role==="reset") return fresh();
  const m=prior[role==="rotate"?(axis+1)%3:axis];
  if(!m) return fresh();
  if(role==="iso") return {w:m.w,P:eyes(m.P.reduce((s,r,i)=>s+r[i],0)/width)};
  return {w:m.w,P:m.P};
}

class Learner {
  constructor(role,prior=null) {
    check(roles.includes(role),"Unknown mode");
    this.role=role;
    this.prior=copy(prior);
    this.fits=arr(3,fresh);
    this.models=arr(3,i=>start(role,i,this.prior));
    this.sent=[0,0,0];
    this.x=arr(3,()=>base.map(()=>0));
    this.last=null;
    this.used=[false,false,false];
  }
  predict() {
    return this.x.map((x,i)=>this.role==="zero"?0:dot(this.models[i].w,x));
  }
  observe(q) {
    if(this.last) this.x.forEach((x,i)=>{
      if(!x.some(Boolean)) return;
      const y=q[i]-this.last[i];
      this.used[i]=true;
      update(this.fits[i],x,y);
      if(!["fixed","zero"].includes(this.role)) update(this.models[i],x,y);
    });
    this.last=q;
    return this.models.map(m=>m.w);
  }
  accept(u) {
    this.x.forEach((x,i)=>{
      x.pop();
      x.unshift(u[i]-this.sent[i]);
    });
    this.sent=u;
  }
  save() {
    const active=["carry","cold","iso","rotate"].includes(this.role);
    if(!active) return this.prior;
    return this.fits.map((f,i)=>this.used[i]?merge(this.prior?.[i],f):this.prior?.[i]??null);
  }
}

function replay(bout,role,prior) {
  const learn=new Learner(role,prior);
  const predictions=bout.map(({q,u})=>{
    const out=learn.predict();
    learn.observe(q);
    learn.accept(u);
    return out;
  });
  return {memory:learn.save(),predictions};
}

function train(rows) {
  return rows.reduce((m,b)=>replay(b,"carry",m).memory,null);
}

module.exports={Learner,replay,train,roles,merge};
if(require.main===module) {
  const {training,panels}=JSON.parse(readFileSync(0,"utf8"));
  const prior=train(training);
  const result=panels.map(rows=>Object.fromEntries(roles.map(role=>{
    let mem=["cold","reset","zero"].includes(role)?null:prior;
    const predictions=rows.map(b=>{
      const r=replay(b,role,mem);
      mem=copy(r.memory);
      return r.predictions;
    });
    return [role,predictions];
  })));
  process.stdout.write(JSON.stringify({prior,result}));
}
