"use strict";
// CL1166. The current joint change can affect more than one future encounter.
const common=require("./common_lift.cjs");
const {lever}=require("./face_response.cjs");
const {pending,derivative}=require("./face_policy.cjs");
const {effects,Joint}=require("./joint_moments.cjs");
const {dot,arr,minus,check}=require("./action_identity.cjs");
const {solve}=require("./desk_response.cjs");
const gravity=-require("../../artifacts/cl666_motion_frame/results.json").symmetric[0][3];
const ordinary=common.coupled;
const issue=Joint.prototype.receipt;
let first=0,rate=0;
Joint.prototype.receipt=function(...args) {
  const e=this.effect,o=e.open;
  first=0;
  if(!e.count && o) {
    rate=o.ratio;
    first=Math.max(0,(o.time-2*o.rise/gravity-e.tick/60)*30+.5);
  }
  return issue.apply(this,args);
};
common.coupled=(surface,filters,w,history,angle,h,pitch,speed)=>{
  if(!(first>0))return {...ordinary(surface,filters,w,history,angle,h,pitch,speed),first:0};
  check(first<h && Number.isFinite(rate),"Missing opening");
  const taps=filters.map(derivative);
  const goal=[pitch,...taps.map(()=>speed)];
  const motion=[angle.reduce((a,b)=>a+b),...taps.map(t=>
    pending(surface,t,w,history,h)+rate*pending(surface,t,w,history,first))];
  const gram=goal.map((_,i)=>goal.map((_,j)=>i!==j?0:i===0?.35**2:.016**2*taps.length));
  const current=arr(3,i=>{
    const lift=taps.map(t=>arr(w[i].length+t.length-1,k=>dot(t,t.map((_,j)=>w[i][k-j]??0))));
    let now;
    for(let k=0;k<h;k++){
      const x=[effects(w[i],h-k)[0],...lift.map(v=>
        (effects(v,h-k)[1]+rate*effects(v,first-k)[1])*lever[i]*.030)];
      x.forEach((a,j)=>x.forEach((b,l)=>gram[j][l]+=a*b));
      if(!k)now=x;
    }
    history[i].forEach((du,k)=>{motion[0]+=du*(effects(w[i],h+k+1)[0]-effects(w[i],k+1)[0]);});
    return now;
  });
  const weights=solve(gram,minus(goal,motion));
  return {pending:motion,change:current.map(x=>dot(x,weights)),first};
};
const player=require("./pose_budget.cjs");
function run(role,sample){
  const out=player.run(role,sample);
  if(out.readout)check(Number.isFinite(out.readout.first),"Missing linked readout");
  return out;
}
module.exports={run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
