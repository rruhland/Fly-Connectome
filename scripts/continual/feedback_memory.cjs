"use strict";
// CL777. Delayed feedback error as a supervised example for an earlier read.
// This class receives public observations, not the simulated event stream.
const {arr,add,scale,minus,dot,check}=require("./action_identity.cjs");
const {step,limitWrite,clamp}=require("./execution_memory.cjs");
const G=-require("../../artifacts/cl666_motion_frame/results.json").symmetric[0][3];
const desired=Math.sqrt(2*G*.16);
const zero=()=>[0,0,0];

function evidence(p,q) {
  if(!p || !q || !(p.vz>0 && q.vz>0 && q.z>p.z)) return null;
  const dt=q.t-p.t;
  if(!(dt>0 && dt<=.085)) return null;
  const v=q.vz-G*dt/2,disc=v*v+2*G*(q.z-.026);
  return disc>0?Math.sqrt(disc):null;
}

function correction(old,base,shadow) {
  return minus(limitWrite(add(old,base),old),limitWrite(add(old,shadow),old));
}

class Feedback {
  constructor(role,state=null) {
    check(["carry","reset","snapshot","mismatch","signed","plain"].includes(role),"Unknown control");
    this.role=role;
    this.state=state && role!=="reset"?JSON.parse(JSON.stringify(state)):{episodes:0,items:[]};
    this.learn=!["signed","plain"].includes(role) && !(role==="snapshot" && this.state.episodes>=2);
    this.old=zero();
    this.previous=null;
    this.used=-1;
    this.wait=[];
    this.pending=[];
    this.cue=null;
  }
  before(obs) {
    this.tick=(this.tick??-1)+1;
    this.note={event:null,examples:0,labels:0};
    this.rise=null;
    for(const q of obs.samples) {
      this.rise??=evidence(this.previous,q);
      this.previous=q;
    }
  }
  retrieve(x) {
    let sum=zero(),mass=.25;
    for(const {input,output,weight} of this.state.items) {
      const d=minus(input,x);
      const f=weight*Math.exp(-.5*dot(d,d));
      sum=add(sum,output,f);
      mass+=f;
    }
    return scale(sum,1/mass);
  }
  read(h,pitch,speed,raw,policy) {
    for(const r of this.pending) {
      const remaining=r.stop-this.tick;
      if(remaining>0) {
        const stale=policy(remaining,r.pitch,r.speed);
        r.output=add(r.output,correction(this.old,raw.change,stale.change));
        r.steps++;
      }
    }
    const c=this.cue;
    if(!c || this.rise==null || c.n===this.used || Math.abs(c.time*30-this.tick-h)>1e-6) return raw;
    this.used=c.n;
    const delta=this.rise-c.rise;
    const x=[delta/.20,h/3,...scale(this.old,1/(34*step)),
             raw.pending.slice(1).reduce((a,b)=>a+b,0)/((raw.pending.length-1)*.2)];
    const adjust=this.role==="plain"?zero():this.role==="signed"?
      arr(3,()=>Math.sign(delta)*step):this.retrieve(x);
    this.note.event={n:c.n,delta,h,adjust,size:this.state.items.length,
      applied:correction(this.old,add(raw.change,adjust),raw.change)};
    if(this.learn) this.pending.push({at:this.tick,stop:this.tick+h,n:c.n,pitch,speed,
                                       input:x,output:zero(),rise:this.rise,steps:0});
    return {...raw,change:add(raw.change,adjust)};
  }
  after(out) {
    this.old=out.issued.slice(1,4);
    const e=out.effect;
    this.cue=e.n?e.cue:(out.opening?{...out.opening,n:0}:null);
    const pending=[];
    for(const r of this.pending) {
      if(this.tick<r.at+2) {pending.push(r); continue;}
      if(!r.steps) continue;
      const output=this.role==="mismatch"?(this.state.prior??zero()):r.output;
      if(this.role==="mismatch") this.state.prior=r.output;
      const item={input:r.input,output,weight:1};
      this.state.items.push(item);
      this.wait.push({item,n:r.n+2,rise:r.rise});
      this.note.examples++;
    }
    this.pending=pending;
    if(e.label) {
      for(const r of this.wait) if(e.n===r.n) {
        const progress=Math.abs(desired-r.rise)-Math.abs(desired-e.label.outgoing);
        r.item.weight=clamp(1+progress/desired,.25,2);
        this.note.labels++;
      }
      this.wait=this.wait.filter(r=>r.n>e.n);
    }
    return this.note;
  }
  save() {
    if(["reset","plain","signed"].includes(this.role)) return null;
    if(this.learn) this.state.episodes++;
    return this.state;
  }
}
module.exports={Feedback,evidence,correction};
