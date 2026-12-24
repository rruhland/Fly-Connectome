"use strict";
// CL961. Only the first current increment is computed. No future joint
// references are sampled. The second constraint uses optical recurrence.
const common=require("./common_lift.cjs");
const {pending,derivative}=require("./face_policy.cjs");
const {lever}=require("./face_response.cjs");
const {effects}=require("./joint_moments.cjs");
const {arr,check,minus,dot}=require("./action_identity.cjs");
const {solve}=require("./desk_response.cjs");
const gravity=-require("../../artifacts/cl666_motion_frame/results.json").symmetric[0][3];

function joint(surface,filters,w,history,angle,h,pitch,speed,interval,later) {
  check(interval>0 && h>0,"Invalid deadlines");
  const taps=filters.map(derivative),times=[h,h+interval];
  const targets=[pitch,...taps.map(()=>speed),0,...taps.map(()=>later)];
  const underway=times.flatMap(t=>[angle.reduce((a,b)=>a+b),...taps.map(a=>pending(surface,a,w,history,t))]);
  const stride=1+taps.length;
  const gram=targets.map((_,i)=>targets.map((_,j)=>i!==j?0:i%stride===0?.35**2:.016**2*taps.length));
  const first=arr(3,i=>{
    const lift=taps.map(a=>arr(w[i].length+a.length-1,k=>dot(a,a.map((_,j)=>w[i][k-j]??0))));
    let start;
    for(let k=0;k<times[1];k++) {
      const x=times.flatMap(t=>[effects(w[i],t-k)[0],...lift.map(v=>effects(v,t-k)[1]*lever[i]*.030)]);
      if(!k) start=x;
      x.forEach((a,j)=>x.forEach((b,l)=>gram[j][l]+=a*b));
    }
    history[i].forEach((du,k)=>times.forEach((t,j)=>{
      underway[j*stride]+=du*(effects(w[i],t+k+1)[0]-effects(w[i],k+1)[0]);
    }));
    return start;
  });
  const coeff=solve(gram,minus(targets,underway));
  return {pending:underway,interval,later,change:first.map(x=>dot(x,coeff))};
}
module.exports={joint};

// This wrapper is also used by other studies so the pitch model and
// two-camera release checks need only one implementation.
function listenReadout(transform) {
  const original=common.coupled;
  let current=null;
  common.coupled=(...args)=>current?transform(current,original,args):original(...args);
  const flight=require("./flight_direction.cjs"),actor=flight.actor;
  let treatment;
  flight.actor=(name,cal,config)=>actor(name,cal,c=>{
    config(c);
    const read=c.readout, context={control:c,treatment};
    c.readout=(...args)=>{
      current=context;
      try { return read(...args); } finally { current=null; }
    };
  });
  const {controller}=require("./body_diversity.cjs");
  const {plant}=require("./recall_plant.cjs");
  require("./response_controls.cjs").listen(header=>{
    treatment=header.treatment;
    const {act,origin}=controller(header);
    const tick=plant(act,header.sign,header.mechanics);
    return {origin,prep:arr(30,()=>tick(null)),tick};
  });
}
module.exports.listenReadout=listenReadout;
if(require.main===module) listenReadout(({control,treatment},original,args)=>{
  check(["broad","period","rest"].includes(treatment),"Unknown intervention");
  const e=control.effect;
  if(!e.count) return original(...args);
  const v=treatment==="period"?Math.sqrt(2*gravity*.16):e.cue?.rise??-e.last.incoming;
  if(!(v>.25)) return original(...args);
  return joint(...args,60*v/gravity,treatment==="rest"?0:args.at(-1));
});
