"use strict";
// CL787. The relevant lead is the time left for a bounded write to have
// a measurable effect, recalculated from the observed current response.
const {Surface}=require("./face_response.cjs");
const {coupled,steady}=require("./common_lift.cjs");
const {effects}=require("./joint_moments.cjs");
const {policy}=require("./shaft_control.cjs");
const {wrap,listen}=require("./lift_interval.cjs");
const {clamp,limitWrite}=require("./execution_memory.cjs");
const {prior}=require("./tool_prior.cjs");
const {ready,degrees}=require("./delayed_contacts.cjs");
const {add,minus,scale,check}=require("./action_identity.cjs");
const bank=require("../../artifacts/cl758_table_tool/prior.json");
const table=require("../../artifacts/cl770_response_population/prior.json").map(x=>x.w);

function decision(role,w,old,h,change) {
  const gain=(role==="table"?table:w).map(a=>role==="cut"?Number(h>1):
    clamp(8*Math.abs(effects(a,h)[0]),0,1));
  const nominal=limitWrite(add(old,change),old);
  const rest=role==="coast"?old:limitWrite(scale(old,.75),old);
  const adjusted=nominal.map((v,i)=>v*gain[i]+rest[i]*(1-gain[i]));
  const target=limitWrite(adjusted,old);
  return {gain,applied:minus(target,nominal),change:minus(target,old)};
}

function actor(role) {
  check(["local","coast","table","cut"].includes(role),"Unknown authority mode");
  const surface=new Surface("encoder");
  surface.coef=prior;
  let old=[0,0,0];
  const act=policy("drift",(w,history,angle,h,pitch,speed)=>{
    const demand=clamp(speed,-steady,steady);
    const raw=coupled(surface,bank,w,history,angle,h,pitch,demand);
    return {...raw,...decision(role,w,old,h,raw.change),demand};
  });
  return (obs,q)=>{
    surface.add(obs.now,scale(minus(q,ready),degrees).slice(1,4),[]);
    const out=act(obs,q);
    old=out.issued.slice(1,4);
    return out;
  };
}
module.exports={actor,decision};
if(require.main===module) listen(({role,sign,swap})=>wrap(actor(role),sign,swap));
