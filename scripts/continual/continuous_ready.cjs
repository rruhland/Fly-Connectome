"use strict";
// CL997. Start play at the actual final receipt after a separate empty-space
// request. Same CL985 readout. No hidden ramp from the nominal position.
const {check,add,minus,scale}=require("./action_identity.cjs");
const {limitWrite,quantize}=require("./execution_memory.cjs");
const {ready,degrees}=require("./delayed_contacts.cjs");
const {actor}=require("./flight_direction.cjs");
const {reference}=require("./learned_ready.cjs");
const {listen}=require("./response_controls.cjs");
const {plant}=require("./recall_plant.cjs");
const {Across,aim}=require("./wrist_return.cjs");
const {model}=require("./body_diversity.cjs");
const {Motion}=require("./motion_credit.cjs");
const {adjust}=require("./roll_feedback.cjs");
const {update}=require("./return_motion.cjs");

function policy(estimate,configure) {
  const origin=reference(estimate);
  let prev=origin.slice(),delay=null;
  const run=actor("plain",null,control=>{
    const e=control.effect;
    const observe=e.observe.bind(e);
    e.observe=(now,q,fit)=>{
      if(fit) fit.time+=1/30-delay;
      return observe(now,q,fit);
    };
    const receive=control.learner.accept.bind(control.learner);
    control.learner.accept=next=>{
      const bounded=limitWrite(add(next,origin),prev);
      for(let j=1;j<=3;j++) {
        const delivered=bounded[j]-origin[j];
        control.tracks[j-1].inputs[0]+=delivered-next[j];
        next[j]=delivered;
      }
      receive(next);
    };
    configure(control);
  });
  function act(obs,q) {
    const encoder=scale(minus(q,ready),degrees).slice(1,4).map(quantize);
    let out={};
    check(obs!==null,"Missing offer");
    {
      if(delay===null) {
        check(obs.delay>=.02 && obs.delay<=.08,"Missing clock");
        delay=obs.delay;
      } else check(obs.delay===undefined,"Repeated clock");
      out=run(obs,add(q,origin,-1/degrees));
      const absolute=add(out.issued,origin);
      check(limitWrite(absolute,prev).every((v,i)=>v===absolute[i]),"Invalid receipt");
      prev=absolute;
      out={...out,mass:[1]};
    }
    return {...out,issued:prev,encoder};
  }
  return {act,origin};
}

function play({estimate,initial,method}) {
  const bank=model(initial,false), eye=new Across(), track=new Motion();
  check(["retain","online"].includes(method),"Unknown roll");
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
      const u=pred?sent+pred.change:(method==="retain"?sent:sent*.75);
      receipt={angle,goal,h,pred,w:track.weights,raw:next[4]};
      next[4]=limitWrite([u],[sent])[0];
      accept(next);
    };
  });
  return {origin,act:(packet,q)=>{
    obs=packet; ask=null; receipt=null;
    const positions=q.slice(1,4).map((v,j)=>quantize((v-ready[j+1])*degrees));
    angle=quantize((q[4]-ready[4])*degrees);
    track.observe(angle,true);
    const pred=bank.observe(positions);
    const out=act(packet,q);
    bank.accept(minus(out.issued,origin).slice(1,4));
    track.accept(out.issued[4]-sent);
    sent=out.issued[4];
    return packet?{...out,pred,across:{view,ask},roll:receipt}:out;
  }};
}
// Reconstruct the previous actions in the evaluator. Only the last issued
// reference and the current encoders are needed by the return controller.
function create({receipts,sign,mechanics,...config}) {
  const {act,origin}=play(config);
  let previous=null;
  const tick=plant((msg,q)=>{
    if(msg.receipt) {
      previous=msg.receipt;
      return {issued:previous};
    }
    if(msg.recover) {
      const encoder=scale(minus(q,ready),degrees).map(quantize);
      previous=update("coordinated",origin,previous,encoder);
      return {issued:previous,encoder};
    }
    return act(msg,q);
  },sign,mechanics);
  const replay=receipts.map(receipt=>tick({receipt}));
  const prep=Array.from({length:30},()=>tick({recover:true}));
  check(previous.every((v,i)=>v===origin[i]),"Unfinished return");
  return {origin,prep:{replay,recovery:prep},tick};
}
module.exports={play,create};
if(require.main===module) listen(create);
