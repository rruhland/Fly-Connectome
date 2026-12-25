"use strict";
// CL993. Isolate online roll learning in the CL985 retained target controller.
const {ready,degrees}=require("./delayed_contacts.cjs");
const {check}=require("./action_identity.cjs");
const {quantize,limitWrite}=require("./execution_memory.cjs");
const {policy}=require("./observed_pitch.cjs");
const {Across,aim}=require("./wrist_return.cjs");
const {plant}=require("./recall_plant.cjs");
const {ringing}=require("./ringing_plant.cjs");
const {listen}=require("./response_controls.cjs");
const {model}=require("./body_diversity.cjs");
const {Motion}=require("./motion_credit.cjs");
const {adjust}=require("./roll_feedback.cjs");

function play({estimate,initial,method}) {
  const bank=model(initial,false), eye=new Across(), track=new Motion();
  check(["fixed","online"].includes(method),"Unknown roll");
  let obs,view,ask,angle,sent=0,receipt;
  const {act,origin}=policy(estimate,control=>{
    control.tracks.forEach((m,j)=>{m.observe=()=>{m.weights=bank.read(j);};});
    const observe=control.effect.observe.bind(control.effect);
    control.effect.observe=(now,q,fit)=>{
      view=eye.observe(obs,q);
      return observe(now,q,fit);
    };
    const route=control.route.bind(control);
    control.route=(response,j)=>{
      const out=route(response,j);
      if(!out || !view) return out;
      const [target,rate,left]=out,desired=target.slice();
      ask=aim(view.fit,obs.now,eye.delay,left);
      desired[4]=ready[4]+ask;
      return [desired,rate,left];
    };
    const accept=control.learner.accept.bind(control.learner);
    control.learner.accept=next=>{
      const h=control.note?.h??null;
      const goal=ask===null?null:ask*degrees;
      const pred=h && goal!==null?adjust(track,angle,h,goal):null;
      const u=pred?sent+pred.change:sent;
      receipt={angle,goal,h,pred,w:track.weights,raw:next[4]};
      next[4]=limitWrite([u],[sent])[0];
      accept(next);
    };
  });
  return {origin,act:(packet,q)=>{
    obs=packet; ask=null; receipt=null;
    const positions=q.slice(1,4).map((v,j)=>quantize((v-ready[j+1])*degrees));
    angle=quantize((q[4]-ready[4])*degrees);
    track.observe(angle,method==="online");
    const pred=bank.observe(positions);
    const out=act(packet,q);
    bank.accept(out.issued.slice(1,4));
    track.accept(out.issued[4]-sent);
    sent=out.issued[4];
    return packet?{...out,pred,across:{view,ask},roll:receipt}:out;
  }};
}
module.exports={adjust,play};
if(require.main===module) listen(config=>{
  const {act,origin}=play(config);
  const tick=(config.ringing?ringing:plant)(act,config.sign,config.mechanics);
  const prep=Array.from({length:30},()=>tick(null));
  return {origin,prep,tick};
});
