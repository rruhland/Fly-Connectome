"use strict";
// CL856. Conditional velocity and velocity-difference readout.
const {check,arr,minus,dot,scale}=require("./action_identity.cjs");
const {solve}=require("./desk_response.cjs");
const {Surface,lever}=require("./face_response.cjs");
const {derivative,pending}=require("./face_policy.cjs");
const {effects}=require("./joint_moments.cjs");
const {ready,degrees}=require("./delayed_contacts.cjs");
const {clamp}=require("./execution_memory.cjs");
const {serve}=require("./observed_pitch.cjs");
const bank=require("../../artifacts/cl758_table_tool/prior.json");
const gravity=-require("../../artifacts/cl666_motion_frame/results.json").symmetric[0][3];

function difference(role,slope,speed,incoming) {
  const e=clamp((1+slope)/(1-slope),.4,1.05);
  const velocity=-Math.max(.25,-incoming);
  const factor=role==="flat"?0:role==="phase"?speed/velocity:1;
  return {e,velocity,delta:-gravity/30*e/(1+e)*factor};
}

function direct(surface,filters,w,history,angle,h,pitch,speed,delta,strength=1) {
  const taps=filters.map(derivative);
  const target=[pitch,...taps.map(()=>speed),...taps.map(()=>delta*strength)];
  const base=(t,r)=>pending(surface,t,w,history,r);
  const diff=fn=>strength*(fn(h+.5)-fn(h-.5));
  const residual=[angle.reduce((a,b)=>a+b),...taps.map(t=>base(t,h)),...taps.map(t=>diff(r=>base(t,r)))];
  const cov=target.map((_,i)=>target.map((_,j)=>i!==j?0:i===0?.35**2:
    .016**2*taps.length*(i<=taps.length?1:2)));
  const first=arr(3,i=>{
    const lift=taps.map(t=>arr(w[i].length+t.length-1,k=>dot(t,t.map((_,j)=>w[i][k-j]??0))));
    let current;
    for(let k=0;k<h;k++) {
      const velocity=(v,r)=>effects(v,r-k)[1]*lever[i]*.030;
      const x=[effects(w[i],h-k)[0],...lift.map(v=>velocity(v,h)),...lift.map(v=>diff(r=>velocity(v,r)))];
      x.forEach((a,j)=>x.forEach((b,l)=>cov[j][l]+=a*b));
      if(!k) current=x;
    }
    history[i].forEach((du,k)=>{
      residual[0]+=du*(effects(w[i],h+k+1)[0]-effects(w[i],k+1)[0]);
    });
    return current;
  });
  const coeff=solve(cov,minus(target,residual));
  return {pending:residual,change:first.map(x=>dot(x,coeff))};
}

function configure(c,role) {
  if(role==="play") return;
  check(["flat","phase","fall","constant"].includes(role),"Bad intervention");
  const e=c.effect,initial=e.slope(),surface=new Surface("encoder");
  const old=e.observe.bind(e);
  e.observe=(now,q,fit)=>{
    surface.add(now,scale(minus(q,ready),degrees).slice(1,4),[]);
    return old(now,q,fit);
  };
  const read=c.readout;
  c.readout=(w,u,q,h,p,v)=>{
    const o=read(w,u,q,h,p,v);
    const cue=e.count?e.cue:e.open;
    const incoming=cue?-cue.rise:e.last.incoming;
    const d=difference(role,role==="constant"?initial:e.slope(),o.demand,incoming);
    const out=direct(surface,bank,w,u,q,h,o.aim,o.demand,d.delta);
    check(Number.isFinite(d.delta) && out.change.every(Number.isFinite),"Invalid local estimate");
    return {...o,...out,...d};
  };
}
module.exports={direct,difference,configure};
if(require.main===module) serve(configure);
