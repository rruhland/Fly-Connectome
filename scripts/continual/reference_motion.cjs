"use strict";
// CL769. The prior covers issued reference changes. Its moments are computed
// once from permitted moves. The actor never samples or chooses a trajectory.
const {arr,check,dot,minus,scale}=require("./action_identity.cjs");
const {step,clamp}=require("./execution_memory.cjs");
const {solve}=require("./desk_response.cjs");
const {Surface,lever}=require("./face_response.cjs");
const {pending,derivative}=require("./face_policy.cjs");
const {effects}=require("./joint_moments.cjs");
const {policy}=require("./shaft_control.cjs");
const {listen,wrap}=require("./lift_interval.cjs");
const {actor:original,steady}=require("./common_lift.cjs");
const bank=require("../../artifacts/cl758_table_tool/prior.json");
const {prior}=require("./tool_prior.cjs");
const limit=Math.floor(3/step), max=8, variance=max*(max+1)/3;
const taps=bank.map(derivative);

function build(length) {
  const n=2*limit+1, adjacent=arr(n,i=>arr(2*max+1,k=>i+k-max).filter(j=>j>=0 && j<n));
  // m[i][k] = E[delta_k | reference i]. R propagates uncentered products.
  let m=arr(n,()=>[]), R=arr(n,()=>[]);
  for(let f=1;f<=length;f++) {
    const means=[],moments=[];
    adjacent.forEach((next,i)=>{
      const avg=g=>next.reduce((s,j)=>s+g(j),0)/next.length;
      means.push(arr(f,k=>avg(j=>k?m[j][k-1]:j-i)));
      moments.push(arr(f,k=>arr(f,l=>avg(j=>
        k && l?R[j][k-1][l-1]:(j-i)*(k+l?m[j][k+l-1]:j-i)))));
    });
    m=means; R=moments;
  }
  return m.map((v,i)=>({mean:scale(v,step),
    cov:R[i].map((row,k)=>row.map((x,l)=>(x-v[k]*v[l])/variance))}));
}

const length=16, memory=build(length);
function contract(position) {
  const a=1-max/limit;
  const impulse=arr(length,k=>k?(a-1)*a**(k-1):1);
  return {mean:arr(length,k=>position*(a-1)*a**k),
    cov:arr(length,k=>arr(length,l=>arr(Math.min(k,l)+1,j=>impulse[k-j]*impulse[l-j])
      .reduce((a,b)=>a+b,0)))};
}

function predict(surface,moments,w,history,angle,h,pitch,speed) {
  const n=Math.ceil(h);
  check(n>=1 && n<=length,"Unsupported read horizon");
  const demand=clamp(speed,-steady,steady);
  const targets=[pitch,...taps.map(()=>demand)];
  const underway=[angle.reduce((a,b)=>a+b),...taps.map(t=>pending(surface,t,w,history,h))];
  const cov=targets.map((_,i)=>targets.map((_,j)=>i!==j?0:i===0?.35**2:.016**2*taps.length));
  const gain=arr(3,i=>{
    const {mean,cov:C}=moments[i];
    const lift=taps.map(t=>arr(w[i].length+t.length-1,k=>
      dot(t,t.map((_,j)=>w[i][k-j]??0))));
    history[i].forEach((du,k)=>{
      underway[0]+=du*(effects(w[i],h+k+1)[0]-effects(w[i],k+1)[0]);
    });
    // J maps reference innovations into measured angle and surface speeds.
    const J=[arr(n,k=>effects(w[i],h-k)[0]),...lift.map(v=>
      arr(n,k=>effects(v,h-k)[1]*lever[i]*.030))];
    const B=J.map(row=>arr(n,k=>dot(row,C[k])));
    J.forEach((row,j)=>{
      underway[j]+=dot(row,mean);
      B.forEach((v,k)=>cov[j][k]+=dot(row,v));
    });
    return B.map(v=>v[0]);
  });
  const z=solve(cov,minus(targets,underway));
  return {change:gain.map((row,i)=>moments[i].mean[0]+dot(row,z)),pending:underway,demand};
}

function actor(role,adaptation="online") {
  if(role==="gradual") return original(role);
  check(["finite","contract"].includes(role),"Invalid reference prior");
  const surface=new Surface("encoder");
  surface.coef=prior;
  let ref=[0,0,0];
  const play=policy("drift",(...args)=>{
    const moments=role==="finite"?ref.map(x=>memory[limit+Math.round(x/step)]):ref.map(contract);
    return predict(surface,moments,...args);
  },adaptation);
  const {ready,degrees}=require("./delayed_contacts.cjs");
  return (obs,q)=>{
    surface.add(obs.now,scale(minus(q,ready),degrees).slice(1,4),[]);
    const out=play(obs,q);
    ref=out.issued.slice(1,4);
    return out;
  };
}
module.exports={build,contract,memory,predict,actor};
if(require.main===module) listen(({role,sign,swap})=>wrap(actor(role),sign,swap));
