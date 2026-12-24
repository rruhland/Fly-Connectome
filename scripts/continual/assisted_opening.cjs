"use strict";
// CL778. Evaluator-only intervention on pitch references on one approach.
const {Surface}=require("./face_response.cjs");
const {coupled,steady}=require("./common_lift.cjs");
const {policy}=require("./shaft_control.cjs");
const {wrap,listen}=require("./lift_interval.cjs");
const {clamp}=require("./execution_memory.cjs");
const {ready,degrees}=require("./delayed_contacts.cjs");
const {prior}=require("./tool_prior.cjs");
const {scale,minus}=require("./action_identity.cjs");
const bank=require("../../artifacts/cl758_table_tool/prior.json");

function intervention({start,targets}) {
  const surface=new Surface("encoder");
  surface.coef=prior;
  let j=0,old=[0,0,0];
  const read=(w,history,angle,h,pitch,speed)=>{
    const demand=clamp(speed,-steady,steady);
    const base=coupled(surface,bank,w,history,angle,h,pitch,demand);
    const next=targets[j-start];
    return next?{...base,demand,teacher:next,change:minus(next,old)}:{...base,demand};
  };
  const act=policy("drift",read);
  return (obs,q)=>{
    surface.add(obs.now,scale(minus(q,ready),degrees).slice(1,4),[]);
    const out=act(obs,q);
    old=out.issued.slice(1,4);
    j++;
    return out;
  };
}
if(require.main===module) listen(({plan,sign,swap})=>wrap(intervention(plan),sign,swap));
