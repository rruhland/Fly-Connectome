"use strict";
// CL861. Public wrist marks and encoder history. No plant or flight labels.
const {ready,degrees}=require("./delayed_contacts.cjs");
const {body,check,mean}=require("./action_identity.cjs");
const {clamp}=require("./execution_memory.cjs");
const {policy}=require("./observed_pitch.cjs");
const {plant}=require("./recall_plant.cjs");
const {listen}=require("./response_controls.cjs");
const gravity=-require("../../artifacts/cl666_motion_frame/results.json").symmetric[0][3];
const speed=Math.sqrt(2*gravity*.16), duration=2*speed/gravity;
const map=body(ready).tangent;

function line(points) {
  const u=mean(points.map(p=>p.u)),v=mean(points.map(p=>p.v));
  const xx=points.reduce((a,p)=>a+(p.v-v)**2,0);
  if(xx<1e3) return null;
  const slope=points.reduce((a,p)=>a+(p.v-v)*(p.u-u),0)/xx;
  return {u,v,slope};
}

function trend(points) {
  const t=points.at(-1).t;
  let a=0,b=0,c=.04**2,d=0,e=0;
  for(const p of points) {
    const dt=p.t-t,w=Math.exp(dt/.08);
    a+=w; b+=w*dt; c+=w*dt*dt; d+=w*p.x; e+=w*p.x*dt;
  }
  const det=a*c-b*b;
  return {x:(c*d-b*e)/det,v:(a*e-b*d)/det,t};
}

class Across {
  constructor() {
    this.q=[]; this.height=[]; this.recent=[]; this.descent=[];
    this.stamp=-Infinity; this.high=-Infinity; this.axis=null;
  }
  observe(obs,q) {
    if(!this.q.length) this.delay=obs.delay;
    this.q.push(q);
    for(const p of obs.samples) if(p) this.height.push({t:p.t-.5,z:p.z});
    for(const mark of obs.hand) {
      if(!mark) continue;
      check(mark.stamp<=obs.now,"Future wrist frame");
      if(mark.stamp<=this.stamp) continue;
      this.stamp=mark.stamp;
      if(!mark.ball || obs.now-this.stamp>.085) continue;
      const [u,v,r]=mark.ball,t=this.stamp;
      check(r>0 && [u,v,r].every(Number.isFinite),"Invalid mark");
      if(!this.axis) {
        if(obs.allowed && this.descent.length>=5 && v<this.high-6)
          this.axis=line(this.descent);
        if(!this.axis) {
          this.descent.push({u,v});
          this.high=Math.max(this.high,v);
          continue;
        }
      }
      const j=clamp(Math.round((t-this.delay+.5)*30),0,this.q.length-1);
      const enc=this.q[j],roll=enc[4]-ready[4],pan=enc[0]-ready[0];
      const z=this.height.findLast(p=>p.t<=t+.025 && t-p.t<=.068)?.z??0;
      // To first order, a positive roll moves a stationary ball to the right.
      const ego=map[0][0]*pan + map[3][4]*roll*z;
      const relative=.020*(u-this.axis.u-this.axis.slope*(v-this.axis.v))/r;
      this.recent=this.recent.filter(p=>t-p.t<=.20);
      this.recent.push({t,raw:.020*(u-239.5)/r+ego,x:relative+ego,ego});
    }
    if(!this.recent.length || obs.now-this.recent.at(-1).t>.085) return null;
    return {line:this.axis,last:this.recent.at(-1),fit:trend(this.recent),
            raw:trend(this.recent.map(p=>({t:p.t,x:p.raw})))};
  }
}

function aim(fit,now,delay,remaining) {
  const x=fit.x+fit.v*(now-fit.t+delay+Math.max(0,remaining/60));
  const need=fit.v+x/(2*duration);
  return clamp(.5011272646126272*need/speed,-3/degrees,3/degrees);
}

function create({variant,estimate,sign,mechanics,swap}) {
  check(!swap && ["play","line","raw","wrong"].includes(variant),"Unknown wrist study role");
  const eye=new Across();
  let obs,view,ask;
  const {act,origin}=policy(estimate,control=>{
    const observe=control.effect.observe.bind(control.effect);
    control.effect.observe=(now,q,fit)=>{
      view=eye.observe(obs,q);
      return observe(now,q,fit);
    };
    const route=control.route.bind(control);
    control.route=(response,j)=>{
      const out=route(response,j);
      if(!out || !view || variant==="play") return out;
      const [target,rate,left]=out;
      const desired=target.slice();
      ask=aim(variant==="raw"?view.raw:view.fit,obs.now,eye.delay,left)*(variant==="wrong"?-1:1);
      desired[4]=ready[4]+ask;
      return [desired,rate,left];
    };
  });
  const tick=plant((packet,q)=>{
    obs=packet; ask=null;
    const out=act(packet,q);
    return packet?{...out,across:{view,ask}}:out;
  },sign,mechanics);
  const prep=Array.from({length:30},()=>tick(null));
  return {origin,prep,tick};
}
module.exports={Across,line,trend,aim,create};
if(require.main===module) listen(create);
