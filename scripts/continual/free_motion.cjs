"use strict";
// CL779. One action from a free-motion inverse. Only the learned weights
// and public read history cross the boundary from training into control.
const {Surface}=require("./face_response.cjs");
const {coupled,steady}=require("./common_lift.cjs");
const {policy}=require("./shaft_control.cjs");
const {wrap,listen}=require("./lift_interval.cjs");
const {clamp}=require("./execution_memory.cjs");
const {ready,degrees}=require("./delayed_contacts.cjs");
const {prior}=require("./tool_prior.cjs");
const {arr,check,dot,scale,minus}=require("./action_identity.cjs");
const bank=require("../../artifacts/cl758_table_tool/prior.json");
const fit=require("../../artifacts/cl779_free_motion/inverse.json");

function inverse(h,pitch,demand,u,q,du,dq) {
  const x=[1,h/10,pitch/3,demand/.3,...scale(u,.5),...scale(minus(q,u),1/1.5),
            ...scale(du,1/.7),...scale(dq,2)];
  const z=[...x,...fit.projection.map(row=>Math.tanh(dot(row,x)))];
  const t=clamp(h,0,13), i=Math.min(12,Math.floor(t)), f=t-i;
  return arr(3,j=>z.reduce((s,v,k)=>s+v*((1-f)*fit.weights[i][k][j]+f*fit.weights[i+1][k][j]),0));
}

function actor(role) {
  check(["all","first"].includes(role),"Unknown free motion role");
  const surface=new Surface("encoder");
  surface.coef=prior;
  let old=[0,0,0],last=[0,0,0],now,forecast=null,done=false;
  const read=(w,history,angle,h,pitch,speed)=>{
    const demand=clamp(speed,-steady,steady);
    // A new optical flight advances the forecast by several read intervals.
    // No collision or teacher signal is available at this point.
    if(forecast!==null && now*30+h>forecast+3) done=true;
    forecast=now*30+h;
    if(role==="all" || !done) {
      const delta=history.map(u=>u[0]);
      return {demand,learned:true,change:inverse(h,pitch,demand,old,angle,delta,minus(angle,last))};
    }
    return {...coupled(surface,bank,w,history,angle,h,pitch,demand),demand};
  };
  const act=policy("drift",read);
  return (obs,q)=>{
    now=obs.now;
    const angle=scale(minus(q,ready),degrees).slice(1,4);
    surface.add(now,angle,[]);
    const out=act(obs,q);
    old=out.issued.slice(1,4);
    last=angle;
    if(out.effect.cue || out.effect.n>=2) done=true;
    return out;
  };
}
module.exports={actor,inverse};
if(require.main===module) listen(({role,sign,swap})=>wrap(actor(role),sign,swap));
