"use strict";
// CL854. Use only measured angles and delivered inputs to recall response fits.
const {check,add,minus,scale,arr}=require("./action_identity.cjs");
const {solve,dot}=require("./desk_response.cjs");
const {step,limitWrite,clamp,quantize}=require("./execution_memory.cjs");
const {ready,degrees}=require("./delayed_contacts.cjs");
const {actor}=require("./flight_direction.cjs");
const {reference}=require("./learned_ready.cjs");
const {install,listen}=require("./response_controls.cjs");
const {Motion}=require("./motion_credit.cjs");
const starting=new Motion().weights;

function fit(sources,j) {
  const a=arr(8,k=>arr(8,l=>sources.reduce((s,r)=>s+r.gram[j][k][l],k===l?.25:0)));
  const b=arr(8,k=>sources.reduce((s,r)=>s+r.rhs[j][k],.25*starting[k]));
  let w=solve(a,b);
  const P=arr(8,i=>solve(a,arr(8,k=>i===k?1:0)));
  return {
    get coefficients(){return w;},
    observe(x,y) {
      if(!x.some(Boolean)) return 0;
      const u=P.map(row=>dot(row,x)),v=1+dot(x,u);
      const error=y-dot(x,w);
      const score=-.5*Math.log(v)-2.5*Math.log1p((error/(1.5*step))**2/(4*v));
      w=add(w,u,error/v);
      for(let i=0;i<8;i++) for(let k=0;k<8;k++) P[i][k]-=u[i]*u[k]/v;
      return score;
    }
  };
}

function recall(variant,history) {
  const pool=variant==="pool",wrong=variant==="wrong";
  const bank=history.filter(s=>s.gram.some(a=>a.some((r,j)=>r[j]>0)));
  const use=pool?[bank]:[[],...(["recall","wrong"].includes(variant)?bank.map(s=>[s]):[])];
  const responses=use.map(v=>arr(3,j=>fit(v,wrong?(j+1)%3:j)));
  let mass=use.length===1?[1]:use.map((_,j)=>j?.5/(use.length-1):.5);
  const inputs=arr(3,()=>Array(8).fill(0));
  let previous=null,last=[0,0,0];
  return {
    observe(q) {
      if(previous) {
        const change=minus(q,previous);
        const logits=responses.map((axes,k)=>axes.reduce(
          (s,m,j)=>s+m.observe(inputs[j],change[j]),Math.log(mass[k])));
        const peak=Math.max(...logits);
        const p=logits.map(z=>Math.exp(z-peak));
        mass=scale(p,1/p.reduce((a,b)=>a+b));
      }
      previous=q;
      return {mass,weights:arr(3,j=>arr(8,i=>responses.reduce((s,m,k)=>s+mass[k]*m[j].coefficients[i],0)))};
    },
    accept(issued) {
      inputs.forEach((x,j)=>{x.pop();x.unshift(issued[j]-last[j]);});
      last=issued;
    }
  };
}

function controller({estimate,variant,history,template}) {
  const origin=reference(estimate);
  const learner=recall(variant,history);
  let prev=[0,0,0,0,0],state,delay=null;
  function configure(control) {
    if(variant==="fixed") install(control,variant,template);
    else if(variant!=="play") {
      control.tracks.forEach((m,j)=>{m.observe=()=>{m.weights=state.weights[j];};});
    }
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
  }
  const run=actor("plain",null,configure);
  function act(obs,q) {
    const encoder=scale(minus(q,ready),degrees).slice(1,4).map(quantize);
    state=learner.observe(encoder);
    let out={};
    if(obs===null) {
      const target=origin.map((v,j)=>prev[j]+clamp(v-prev[j],-2*step,2*step));
      prev=limitWrite(target,prev);
    } else {
      if(delay===null) {
        check(obs.delay>=.02 && obs.delay<=.08,"Missing clock");
        delay=obs.delay;
      } else check(obs.delay===undefined,"Repeated clock");
      out=run(obs,add(q,origin,-1/degrees));
      const absolute=add(out.issued,origin);
      check(limitWrite(absolute,prev).every((v,i)=>v===absolute[i]),"Invalid receipt");
      prev=absolute;
      out={...out,mass:state.mass};
    }
    learner.accept(prev.slice(1,4));
    return {...out,issued:prev,encoder};
  }
  return {act,origin};
}
module.exports={fit,recall,controller};

// Simulation dispatch stays separate from the learner.
if(require.main===module) {
  const {plant}=require("./recall_plant.cjs");
  listen(({sign,mechanics,swap,...publicHeader})=>{
    check(!swap,"Unexpected lens configuration");
    const {act,origin}=controller(publicHeader);
    const tick=plant(act,sign,mechanics);
    const prep=Array.from({length:30},()=>tick(null));
    check(origin.every((x,i)=>x===prep.at(-1).issued[i]),"Incomplete adjustment");
    return {origin,prep,tick};
  });
}
