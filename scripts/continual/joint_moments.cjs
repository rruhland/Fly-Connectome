"use strict";
// CL739. A direct conditional mean for ONE issued increment. No simulator
// state, route search, future commands, or sequences of training strokes.
const {createInterface}=require("node:readline");
const {check,arr,body,minus,scale,dot}=require("./action_identity.cjs");
const {Motion}=require("./motion_credit.cjs");
const {Flight,opening}=require("./first_flight.cjs");
const {Direction}=require("./pitch_bias.cjs");
const {policy}=require("./exposure_motor.cjs");
const {ready,degrees}=require("./delayed_contacts.cjs");
const {clamp,limitWrite}=require("./execution_memory.cjs");
const {environment}=require("./recorded_motion.cjs");
const {create:early}=require("./first_repeat.cjs");
const rates=body(ready).tangent[2].slice(1,4).map(x=>x*30/degrees);
const sum=a=>a.reduce((x,y)=>x+y,0);

// h is the age in exchanges of an already issued change when evaluated.
// Interpolate displacements on the read clock and rates at interval centers.
function effects(w,h) {
  const k=Math.floor(h-.5),f=h-.5-k;
  const velocity=h<=0?0:(1-f)*(w[k]??0)+f*(w[k+1]??0);
  return [sum(w.map((x,i)=>x*clamp(h-i,0,1))),velocity];
}

// Conditional first increment given a pair of scalar movement outcomes.
// The 2x2 Gram matrix is the covariance under identical uncorrelated
// variation of each joint increment. The ridge is in the outcome's units.
function direct(weights,history,angle,h,pitch,speed) {
  let p=sum(angle),v=0;
  let aa=.35**2,av=0,vv=.016**2;
  const rows=[];
  weights.forEach((w,i)=>{
    for(let k=0;k<h;k++) {
      const [a,b]=effects(w,h-k),s=b*rates[i];
      if(!k) rows.push([a,s]);
      aa+=a*a; av+=a*s; vv+=s*s;
    }
    history[i].forEach((du,k)=>{
      const [a,b]=effects(w,h+k+1);
      p+=du*(a-effects(w,k+1)[0]);
      v+=du*b*rates[i];
    });
  });
  const det=aa*vv-av*av;
  check(h>0 && det>0,"Invalid readout");
  const x=(vv*(pitch-p)-av*(speed-v))/det;
  const y=(aa*(speed-v)-av*(pitch-p))/det;
  return {pending:[p,v],change:rows.map(row=>dot(row,[x,y]))};
}

class Joint extends Flight {
  constructor(effect,role,readout=direct) {
    super(effect,true);
    this.readout=readout;
    this.role=role;
    this.tracks=arr(3,()=>new Motion());
    this.active=false;
  }
  before(action,q) {
    super.before(action,q);
    this.angle=scale(minus(q,ready),degrees).slice(1,4);
    this.tracks.forEach((m,i)=>m.observe(this.angle[this.role==="broken"?(i+1)%3:i],this.role!=="frozen"));
  }
  receipt(issued) {
    const e=this.effect,now=e.tick/60,c=e.count?e.cue:e.open;
    const ask=c??(e.count?e.last:null);
    this.active ||= !!ask;
    const old=this.learner.sent.slice(1,4);
    if(this.active) {
      const h=ask?(ask.time-now)*30:0;
      let target=old.map(x=>x*.75);
      if(h>0) {
        // The first shared across-flight estimate is corrected by the
        // shaft camera after two more marks, then updated from increments.
        const vy=e.count===0||(!c && e.count===1)?e.view.vy:
          (e.count===1||(!c && e.count===2)?e.view.early_y:null)??c?.y??e.incoming;
        const incoming=c?c.rise:-ask.incoming;
        const pitch=clamp(-.5011272646126272*(vy??0)*degrees/Math.max(.25,incoming),-4,4);
        const weights=this.tracks.map(m=>m.weights);
        const history=this.tracks.map(m=>m.inputs);
        const out=this.readout(weights,history,this.angle,h,pitch,ask.effort);
        target=old.map((x,i)=>x+out.change[i]);
        this.note={h,pitch,speed:ask.effort,...out,weights};
      }
      // Replace only the three pitch components before accepting the
      // receipt. Both learners see the issued value after quantization.
      issued.splice(1,3,...limitWrite(target,old));
    }
    this.tracks.forEach((m,i)=>m.accept(issued[1+i]-old[i]));
    super.receipt(issued);
  }
}

function actor(role,readout=direct) {
  check(["online","frozen","broken"].includes(role),"Invalid comparison");
  const e=new Direction("direction"),observe=e.observe.bind(e);
  e.observe=(now,q,fit)=>{
    if(fit && (!e.count || (e.count===1 && !e.cue))) {
      fit.velocity[0]=e.view.vx??0;
      fit.velocity[1]=e.view.vy??0;
    } else if(fit && e.count===1 && e.view.early_y!=null) fit.velocity[1]=e.view.early_y;
    const v=observe(now,q,fit);
    opening(e,now);
    return v;
  };
  const control=new Joint(e,role,readout);
  const act=policy("clock",e,undefined,control);
  return (obs,q)=>{
    e.view=obs.drift;
    control.note=null;
    const out=act(obs,q);
    return {...out,opening:e.open??null,readout:control.note};
  };
}

function create(role,sign,swap) {
  return role==="early"?early(role,sign,swap):environment(actor(role),sign,swap);
}
module.exports={effects,direct,Joint,actor,create};
if(require.main===module) {
  let step;
  createInterface({input:process.stdin}).on("line",line=>{
    const msg=JSON.parse(line);
    if(msg.role) step=create(msg.role.role,msg.role.sign,msg.role.swap);
    process.stdout.write(JSON.stringify(step(msg.sample))+"\n");
  });
}
