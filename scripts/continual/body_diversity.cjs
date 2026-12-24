"use strict";
// CL864. One covariance across three joints. Every update uses a delivered encoder.
const {ready,degrees}=require("./delayed_contacts.cjs");
const {dot,check}=require("./action_identity.cjs");
const {quantize}=require("./execution_memory.cjs");
const {policy}=require("./observed_pitch.cjs");
const {Across,aim}=require("./wrist_return.cjs");
const {plant}=require("./recall_plant.cjs");
const {listen}=require("./response_controls.cjs");

function model({mean,P},frozen) {
  const w=mean.slice(), cov=P.map(r=>r.slice());
  const x=new Array(24).fill(0);
  let last=null,sent=[0,0,0];
  return {
    observe(q) {
      const pred=[0,1,2].map(j=>dot(w.slice(8*j,8*j+8),x.slice(8*j,8*j+8)));
      // Evaluate all forecasts before any axis updates. Condition on the whole read.
      if(last && !frozen) for(let j=0;j<3;j++) {
        const input=x.map((v,k)=>Math.floor(k/8)===j?v:0);
        if(!input.some(Boolean)) continue;
        const gain=cov.map(row=>dot(row,input)),den=1+dot(input,gain);
        check(den>=1-1e-9,"Invalid posterior");
        const residual=q[j]-last[j]-dot(input,w);
        for(let k=0;k<24;k++) {
          w[k]+=gain[k]*residual/den;
          for(let l=0;l<24;l++) cov[k][l]-=gain[k]*gain[l]/den;
        }
      }
      last=q;
      return pred;
    },
    accept(u) {
      for(let j=0;j<3;j++) {
        const k=8*j;
        x.copyWithin(k+1,k,k+7);
        x[k]=u[j]-sent[j];
      }
      sent=u;
    },
    read:j=>w.slice(8*j,8*j+8)
  };
}

function controller({estimate,initial,frozen}) {
  const bank=model(initial,frozen), eye=new Across();
  let obs,view,ask;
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
  });
  return {origin,act:(packet,q)=>{
    obs=packet; ask=null;
    const positions=q.slice(1,4).map((v,j)=>quantize((v-ready[j+1])*degrees));
    const pred=bank.observe(positions);
    const out=act(packet,q);
    check(out.encoder.every((a,i)=>a===positions[i]),"Bad sensor units");
    bank.accept(out.issued.slice(1,4));
    return packet?{...out,pred,across:{view,ask}}:out;
  }};
}

module.exports={model,controller};
if(require.main===module) listen(({sign,mechanics,estimate,initial,frozen})=>{
  const {act,origin}=controller({estimate,initial,frozen});
  const tick=plant(act,sign,mechanics);
  const prep=Array.from({length:30},()=>tick(null));
  return {origin,prep,tick};
});
