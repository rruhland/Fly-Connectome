"use strict";
// CL1154. Two response estimates in a shared conditional joint readout.
const common=require("./common_lift.cjs");
const {lever}=require("./face_response.cjs");
const {pending,derivative}=require("./face_policy.cjs");
const {effects}=require("./joint_moments.cjs");
const {dot,arr,minus,check}=require("./action_identity.cjs");
const {solve}=require("./desk_response.cjs");
let slow,mode;
function coupled(surface,filters,fast,history,angle,h,pitch,speed) {
  const pose=arr(3,j=>slow.read(j)),lift=mode==="split"?fast:pose;
  const taps=filters.map(derivative);
  const target=[pitch,...taps.map(()=>speed)];
  const underway=[angle.reduce((a,b)=>a+b),...taps.map(t=>pending(surface,t,lift,history,h))];
  const gram=target.map((_,i)=>target.map((_,j)=>i!==j?0:i===0?.35**2:.016**2*taps.length));
  const first=arr(3,i=>{
    const shape=taps.map(t=>arr(7+t.length,k=>dot(t,t.map((_,j)=>lift[i][k-j]??0))));
    let current;
    for(let k=0;k<h;k++) {
      const x=[effects(pose[i],h-k)[0],...shape.map(v=>effects(v,h-k)[1]*lever[i]*.030)];
      x.forEach((a,j)=>x.forEach((b,l)=>gram[j][l]+=a*b));
      if(!k)current=x;
    }
    history[i].forEach((du,k)=>{
      underway[0]+=du*(effects(pose[i],h+k+1)[0]-effects(pose[i],k+1)[0]);
    });
    return current;
  });
  const coeff=solve(gram,minus(target,underway));
  return {pending:underway,change:first.map(x=>dot(x,coeff)),pose,mode};
}
common.coupled=coupled;
const player=require("./exit_memory.cjs");
// Load the original opening and motor before the observer dependency can
// load flight_direction with an older copy of the decision functions.
const {Span}=require("./span_fit.cjs");
const {Observer}=require("./position_response.cjs");
const {observe,accept}=Observer.prototype;
Observer.prototype.observe=function(q,update) {
  check(update,"Expected online history");
  slow.sample(q);
  return observe.call(this,q,update);
};
Observer.prototype.accept=function(u) {
  accept.call(slow,u);
  accept.call(this,u);
};
function run(role,sample) {
  if(role?.commands?.length) {
    mode=role.span;
    slow=new Span(role.response);
    check(["split","long"].includes(mode),"Missing response choice");
  }
  const out=player.run(role,sample);
  if(out.opening)check(Number.isFinite(out.opening.ratio),"Missing optical prior");
  if(out.readout)check(out.readout.mode===mode && out.readout.pose,"Missing span readout");
  return out;
}
module.exports={run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
