"use strict";
// CL869. Direct bounded response for multiple uncertain outcomes.
const {check,dot,minus,add,arr}=require("./action_identity.cjs");
const {step,clamp,quantize}=require("./execution_memory.cjs");
const {solve}=require("./desk_response.cjs");
const {effects}=require("./joint_moments.cjs");
const {lever}=require("./face_response.cjs");
const {derivative}=require("./face_policy.cjs");
const {policy}=require("./observed_pitch.cjs");
const {ready,degrees}=require("./delayed_contacts.cjs");
const {model}=require("./body_diversity.cjs");
const {Across,aim}=require("./wrist_return.cjs");
const {plant}=require("./recall_plant.cjs");
const {listen}=require("./response_controls.cjs");
const gravity=-require("../../artifacts/cl666_motion_frame/results.json").symmetric[0][3];
const taps=require("../../artifacts/cl758_table_tool/prior.json").map(derivative);
const L=8*step, ridge=[.35**2,...taps.map(()=>.016**2*taps.length)];

function columns(w,h) {
  const rows=[], current=[];
  for(let j=0;j<w.length;j++) {
    const lift=taps.map(t=>arr(w[j].length+t.length-1,k=>
      dot(t,t.map((_,i)=>w[j][k-i]??0))));
    for(let k=0;k<h;k++) {
      const row=[effects(w[j],h-k)[0],...lift.map(v=>effects(v,h-k)[1]*lever[j]*.030)];
      if(!k) current.push(row);
      rows.push(row);
    }
  }
  return {rows,current};
}

function dual(rows,residual) {
  const n=residual.length;
  function evaluate(x,full) {
    const g=x.map((v,i)=>v*ridge[i]-residual[i]);
    const A=full?arr(n,i=>arr(n,j=>i===j?ridge[i]:0)):null;
    let loss=.5*dot(x,g)-.5*dot(x,residual);
    for(const r of rows) {
      const z=dot(r,x)/L,a=Math.abs(z);
      loss+=L*L*(a+Math.log1p(Math.exp(-2*a))-Math.LN2);
      if(!full) continue;
      const u=Math.tanh(z);
      for(let i=0;i<n;i++) {
        g[i]+=L*r[i]*u;
        for(let j=0;j<n;j++) A[i][j]+=r[i]*r[j]*(1-u*u);
      }
    }
    return {loss,g,A};
  }
  let x=arr(n,()=>0);
  for(let iter=0;iter<48;iter++) {
    const {g,A,loss}=evaluate(x,true);
    if(Math.max(...g.map(Math.abs))<1e-9) return x;
    const dx=solve(A,g);
    let f=1;
    while(evaluate(add(x,dx,-f),false).loss>loss-.25*f*dot(g,dx)+1e-13*(1+Math.abs(loss))) {
      f/=2;
      check(f>1e-12,"No dual progress");
    }
    x=add(x,dx,-f);
  }
  throw Error("Outcome moments failed");
}

function bound(w,h,base) {
  const {rows,current}=columns(w,h);
  const residual=minus([base.aim,...taps.map(()=>base.demand)],base.pending);
  const x=dual(rows,residual);
  return {...base,dual:x,change:current.map(r=>L*Math.tanh(dot(r,x)/L))};
}

function recall(open,ratio) {
  const rise=open.rise*ratio/.8;
  const time=open.time+2*(rise-open.rise)/gravity;
  if(time<=open.at || time-open.at>=14/30 || rise<=.25) return open;
  const effort=(Math.sqrt(2*gravity*.16)-ratio*rise)/(1+ratio);
  return {...open,rise,time,effort:clamp(effort,-.45,.45)};
}

function create({initial,estimate,method,memory,sign,mechanics},configure=null) {
  check(["plain","power","carry","both","wrong"].includes(method),"Unknown condition");
  const bank=model(initial,false), eye=new Across();
  let obs,view,ask,initialOpen=null,used=null;
  const {act,origin}=policy(estimate,control=>{
    const read=control.readout;
    if(["power","both","wrong"].includes(method))
      control.readout=(...args)=>bound(args[0],args[3],read(...args));
    control.tracks.forEach((m,j)=>{m.observe=()=>{m.weights=bank.read(j);};});
    const e=control.effect,observe=e.observe.bind(e);
    e.observe=(now,q,fit)=>{
      view=eye.observe(obs,q);
      const effort=observe(now,q,fit);
      if(e.open && !initialOpen) {
        initialOpen=e.open;
        if(memory!==null && ["carry","both","wrong"].includes(method)) {
          used=method==="wrong"?clamp(1.6-memory,.4,1.05):memory;
          e.open=recall(e.open,used);
        }
      }
      return effort;
    };
    if(configure) configure(control);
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
  const tick=plant((packet,q)=>{
    obs=packet; ask=null;
    const positions=q.slice(1,4).map((v,j)=>quantize((v-ready[j+1])*degrees));
    const pred=bank.observe(positions);
    const out=act(packet,q);
    bank.accept(out.issued.slice(1,4));
    return packet?{...out,pred,across:{view,ask},rebound:{initialOpen,used}}:out;
  },sign,mechanics);
  const prep=Array.from({length:30},()=>tick(null));
  return {origin,prep,tick};
}
module.exports={columns,dual,bound,recall,create};
if(require.main===module) listen(create);
