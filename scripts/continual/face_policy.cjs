"use strict";
// CL745. The learner receives only issued values, available camera packets
// and quantized encoders. A new offer clears motion but can retain the fit.
const {createInterface}=require("node:readline");
const {Surface,lever}=require("./face_response.cjs");
const {actor,direct,effects}=require("./joint_moments.cjs");
const {ready,degrees}=require("./delayed_contacts.cjs");
const {check,minus,scale,dot,arr}=require("./action_identity.cjs");
const {environment}=require("./recorded_motion.cjs");
const {create:early}=require("./first_repeat.cjs");

function derivative(coef) {
  // Displacement correction b * dz implies velocity gain I + b - z^-1 b.
  return [1+coef[0],...coef.slice(1).map((v,i)=>v-coef[i]),-coef.at(-1)];
}

function pending(surface,taps,w,history,h) {
  const dz=surface.changes(surface.z.length-1);
  function base(k) {
    if(k<0) return (dz[-1-k]??0)*.030;
    let v=0;
    for(let i=0;i<3;i++) for(let j=0;j<8;j++)
      v+=history[i][j]*(w[i][k+j+1]??0)*lever[i]*.030;
    return v;
  }
  // Integer k denotes the interval from k to k+1. Negative indices are
  // past measurements, others contain effects of already issued changes.
  return dot(taps,taps.map((_,i)=>{
    const at=h-i-.5,k=Math.floor(at),f=at-k;
    return (1-f)*base(k)+f*base(k+1);
  }));
}

function conditional(surface,w,history,angles,h,pitch,speed) {
  if(!surface.coef.some(Boolean)) return direct(w,history,angles,h,pitch,speed);
  const taps=derivative(surface.coef);
  let p=angles.reduce((a,b)=>a+b);
  const v=pending(surface,taps,w,history,h);
  let aa=.35**2,av=0,vv=.016**2;
  const gain=arr(3,i=>{
    const lift=arr(w[i].length+taps.length-1,k=>
      dot(taps,taps.map((_,j)=>w[i][k-j]??0)));
    let first;
    for(let k=0;k<h;k++) {
      const a=effects(w[i],h-k)[0],s=effects(lift,h-k)[1]*lever[i]*.030;
      aa+=a*a;av+=a*s;vv+=s*s;
      if(!k) first=[a,s];
    }
    history[i].forEach((du,k)=>{
      p+=du*(effects(w[i],h+k+1)[0]-effects(w[i],k+1)[0]);
    });
    return first;
  });
  const det=aa*vv-av*av;
  check(det>0,"Degenerate motion covariance");
  const update=[(vv*(pitch-p)-av*(speed-v))/det,(aa*(speed-v)-av*(pitch-p))/det];
  return {pending:[p,v],change:gain.map(g=>dot(g,update))};
}

function learner(mode,memory) {
  const surface=new Surface(mode,memory);
  const act=actor("online",conditional.bind(null,surface));
  const policy=(obs,q)=>{
    const angle=scale(minus(q,ready),degrees).slice(1,4);
    surface.add(obs.now,angle,obs.frames);
    const out=act(obs,q);
    return {...out,coef:surface.coef};
  };
  return {policy,save:()=>surface.save()};
}

function create({role,sign,swap,memory}) {
  if(role==="early") return {run:early(role,sign,swap),save:()=>null};
  const {policy,save}=learner(role,memory);
  return {run:environment(policy,sign,swap),save};
}
module.exports={conditional,pending,derivative,learner,create};
if(require.main===module) {
  let trial;
  createInterface({input:process.stdin}).on("line",line=>{
    const {role,sample}=JSON.parse(line);
    if(role && role!=="save") trial=create(role);
    const reply=role==="save"?trial.save():trial.run(sample);
    process.stdout.write(JSON.stringify(reply)+"\n");
  });
}
