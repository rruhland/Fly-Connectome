"use strict";
// CL867. All learning is from previously issued targets and the current encoder.
const {ready,degrees}=require("./delayed_contacts.cjs");
const {check}=require("./action_identity.cjs");
const {quantize,limitWrite}=require("./execution_memory.cjs");
const {policy}=require("./observed_pitch.cjs");
const {Across,aim}=require("./wrist_return.cjs");
const {plant}=require("./recall_plant.cjs");
const {listen}=require("./response_controls.cjs");
const {model}=require("./body_diversity.cjs");
const {Motion}=require("./motion_credit.cjs");
const {effects}=require("./joint_moments.cjs");

function adjust(track,q,h,goal) {
  const cumulative=t=>effects(track.weights,t)[0];
  let pending=q,variance=.35**2;
  track.inputs.forEach((u,k)=>pending+=u*(cumulative(h+k+1)-cumulative(k+1)));
  for(let j=0;j<h;j++) variance+=cumulative(h-j)**2;
  return {pending,change:(goal-pending)*cumulative(h)/variance};
}

function play({estimate,initial,method}) {
  const bank=model(initial,false), eye=new Across(), track=new Motion();
  check(["table","follow","fixed","online","shift"].includes(method),"Unknown roll");
  let obs,view,ask,angle,previous=0,sent=0,receipt;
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
      const u=!pred?sent*.75:method==="follow"?goal:sent+pred.change;
      receipt={angle,goal,h,pred,w:track.weights,raw:next[4]};
      if(method!=="table") next[4]=limitWrite([u],[sent])[0];
      accept(next);
    };
  });
  return {origin,act:(packet,q)=>{
    obs=packet; ask=null; receipt=null;
    const positions=q.slice(1,4).map((v,j)=>quantize((v-ready[j+1])*degrees));
    angle=quantize((q[4]-ready[4])*degrees);
    track.observe(method==="shift"?previous:angle,["online","shift"].includes(method));
    previous=angle;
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
  const tick=plant(act,config.sign,config.mechanics);
  const prep=Array.from({length:30},()=>tick(null));
  return {origin,prep,tick};
});
