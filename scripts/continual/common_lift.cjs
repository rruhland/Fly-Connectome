"use strict";
// CL761. Penalize disagreement on the surface speed over learned response filters.
const {readFileSync}=require("node:fs");
const {Surface,lever}=require("./face_response.cjs");
const {conditional,pending,derivative}=require("./face_policy.cjs");
const {policy}=require("./shaft_control.cjs");
const {effects}=require("./joint_moments.cjs");
const {listen,wrap}=require("./lift_interval.cjs");
const {solve}=require("./desk_response.cjs");
const {step,clamp}=require("./execution_memory.cjs");
const {check,minus,scale,arr,dot}=require("./action_identity.cjs");
const {ready,degrees}=require("./delayed_contacts.cjs");
const {prior}=require("./tool_prior.cjs");
const bank=JSON.parse(readFileSync("artifacts/cl758_table_tool/prior.json","utf8"));
const steady=lever.reduce((s,g)=>s+Math.abs(g)*.030*8*step,0);

function coupled(surface,filters,w,history,angle,h,pitch,speed) {
  check(filters.length && h>0,"Missing constraints");
  const taps=filters.map(derivative);
  const targets=[pitch,...taps.map(()=>speed)];
  const underway=[angle.reduce((a,b)=>a+b),...taps.map(t=>pending(surface,t,w,history,h))];
  const cov=targets.map((_,i)=>targets.map((_,j)=>i!==j?0:i===0?.35**2:.016**2*taps.length));
  const first=arr(3,i=>{
    const lift=taps.map(t=>arr(w[i].length+t.length-1,k=>
      dot(t,t.map((_,j)=>w[i][k-j]??0))));
    let current;
    for(let k=0;k<h;k++) {
      const x=[effects(w[i],h-k)[0],...lift.map(v=>effects(v,h-k)[1]*lever[i]*.030)];
      x.forEach((a,j)=>x.forEach((b,l)=>cov[j][l]+=a*b));
      if(!k) current=x;
    }
    history[i].forEach((du,k)=>{
      underway[0]+=du*(effects(w[i],h+k+1)[0]-effects(w[i],k+1)[0]);
    });
    return current;
  });
  const coeff=solve(cov,minus(targets,underway));
  return {pending:underway,change:first.map(x=>dot(x,coeff))};
}

function actor(role) {
  check(["full","gradual","cap"].includes(role),"Unknown arm");
  const surface=new Surface("encoder");
  surface.coef=prior;
  const read=(w,history,angle,h,pitch,speed)=>{
    const demand=role==="full"?speed:clamp(speed,-steady,steady);
    const args=[w,history,angle,h,pitch,demand];
    const outcome=role==="cap"?conditional(surface,...args):coupled(surface,bank,...args);
    return {...outcome,demand};
  };
  const act=policy("drift",read);
  return (obs,q)=>{
    surface.add(obs.now,scale(minus(q,ready),degrees).slice(1,4),[]);
    return act(obs,q);
  };
}
module.exports={coupled,actor,steady};
if(require.main===module) listen(({role,sign,swap})=>wrap(actor(role),sign,swap));
