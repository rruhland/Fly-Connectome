"use strict";
// CL728. Simulator-only shoulder mode, excited by issued angle changes.
// No contact, user-triggered trajectory, or hard reset at the start of a hold.
const {parse,mean,dot,minus,requireThat}=require("./desk_response.cjs");
const {Plant}=require("./lag_probe.cjs");
const {clamp}=require("./execution_memory.cjs");
const gain=require("../../artifacts/cl696_desk_response/results.json").gain;

function basis(seconds,{omega,decay}) {
  if(seconds<=0) return [0,0];
  const k=Math.exp(-decay*seconds),phase=omega*seconds;
  const secondary=k*Math.sin(phase);
  return [1-k*Math.cos(phase)-decay/omega*secondary,secondary];
}

function terms(steps,fraction,params) {
  let a=0,b=0;
  for(let i=0;i<steps.length;i++) {
    const u=steps[i][0];
    if(!u) continue;
    const [x,y]=basis((i+fraction-.96)/30,params);
    a+=u*x;
    b+=u*y;
  }
  return [a,b];
}

function shoulder(old,steps,fraction,params) {
  const [a,b]=terms(steps,fraction,params);
  return old+params.blend*(a-old)+params.sine*b;
}

function history(trial,params) {
  const body=new Plant(gain,"curve",false);
  return trial.map(r=>{
    const old=body.q[0];
    const [x,y]=terms(body.steps,1,params);
    const out={ms:r.t,actual:r.q[0],old,a:x-old,b:y,
      fitted:shoulder(old,body.steps,1,params)};
    body.advance(r.u);
    return out;
  });
}

const diff=x=>minus(x.slice(1),x.slice(0,-1));
const mae=x=>mean(x.map(Math.abs));
function identify(trial) {
  const last=trial.findLastIndex(r=>r.du[0]!==0);
  const starts=[633.04,766.15,866.24].map(ms=>trial.find(r=>r.t===ms));
  const [first,low,next]=starts;
  requireThat(first.q[0]>0 && low.q[0]<0 && next.q[0]>0,"Extrema moved");
  const period=(next.t-first.t)*.001;
  const params={omega:2*Math.PI/period,decay:Math.log(first.q[0]/next.q[0])/period,blend:0,sine:0};
  const rows=history(trial,params).slice(last);
  const values=k=>diff(rows.map(r=>r[k]));
  const a=values("a"),b=values("b"),err=minus(values("actual"),values("old"));
  const aa=dot(a,a),ab=dot(a,b),bb=dot(b,b),ac=dot(a,err),bc=dot(b,err);
  // Interior and constrained extrema of the two-parameter least squares.
  const candidates=[[ (ac*bb-bc*ab)/(aa*bb-ab*ab),(bc*aa-ac*ab)/(aa*bb-ab*ab)],
    ...[0,1].map(x=>[x,clamp((bc-x*ab)/bb,-.5,.5)]),
    ...[-.5,.5].map(y=>[clamp((ac-y*ab)/aa,0,1),y])];
  const loss=([x,y])=>err.reduce((s,v,i)=>s+(v-a[i]*x-b[i]*y)**2,0);
  [params.blend,params.sine]=candidates.filter(([x,y])=>x>=0 && x<=1 && Math.abs(y)<=.5)
    .sort((u,v)=>loss(u)-loss(v))[0];
  return params;
}

function summary(rows) {
  function stats(key) {
    const delta=diff(rows.map(r=>r[key]));
    const signs=delta.flatMap((v,i)=>Math.abs(v)*1000>3*(rows[i+1].ms-rows[i].ms)?[Math.sign(v)]:[]);
    return {position:mae(rows.map(r=>r[key]-r.actual)),
      increment:mae(minus(delta,diff(rows.map(r=>r.actual)))),
      path:delta.reduce((s,v)=>s+Math.abs(v),0),
      late:delta.reduce((s,v,i)=>s+(rows[i].ms-rows[0].ms>=100?Math.abs(v):0),0),
      reversals:signs.slice(1).filter((v,i)=>v!==signs[i]).length};
  }
  return {actual:stats("actual"),old:stats("old"),fitted:stats("fitted")};
}

function analyze(csv) {
  const trials=parse(csv).filter(t=>t[0].id>=51);
  const params=identify(trials.find(t=>t[0].id===56));
  const results=trials.map(t=>{
    const rows=history(t,params),last=t.findLastIndex(r=>r.wrote);
    const tail=rows.slice(last);
    return {id:t[0].id,all:summary(rows),tail:tail.length>=2?summary(tail):null,
      readings:rows.map(({ms,actual,old,fitted})=>({ms,actual,old,fitted}))};
  });
  const other=results.filter(r=>r.id!==56),s=results.find(r=>r.id===56).tail;
  const test=k=>({wins:other.filter(r=>r.all.fitted[k]<r.all.old[k]).length,
    old:mean(other.map(r=>r.all.old[k])),fitted:mean(other.map(r=>r.all.fitted[k]))});
  const increment=test("increment"),position=test("position");
  return {params,increment,position,nominal:increment.wins>=5 && position.fitted<=position.old,
    stress:s.fitted.reversals>=1 && s.fitted.late>=.5*s.actual.late &&
      s.fitted.increment<s.old.increment,results};
}

module.exports={shoulder,analyze,basis};
if(require.main===module) {
  const root="aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91:artifacts/real_bouncing/desk65/readings.csv";
  const csv=require("node:child_process").execFileSync("git",["show",root],{encoding:"utf8"});
  process.stdout.write(JSON.stringify(analyze(csv),null,2)+"\n");
}
