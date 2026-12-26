"use strict";
// CL1172. Share estimated pitch across joints inside the preparation envelope.
const {check}=require("./action_identity.cjs");
const {clamp,step}=require("./execution_memory.cjs");
const common=require("./common_lift.cjs");
const first=require("./first_flight.cjs");
// learned_ready also imports the flight controller. Defer these two callbacks
// until exit_memory has registered the original optical and pitch rules.
const coupled=common.coupled;
common.coupled=(...args)=>common.coupled(...args);
first.opening=(...args)=>first.opening(...args);
const ready=require("./learned_ready.cjs");
common.coupled=coupled;
let previous,header;
function target(estimate,u) {
  const last=u.slice(1,4).map(v=>Math.round(v/step));
  const lower=last.map(v=>Math.max(-18,v-30));
  const upper=last.map(v=>Math.min(18,v+30));
  const desired=clamp(Math.round(-estimate/(3*step)),-18,18);
  const x=last.map((_,i)=>clamp(desired,lower[i],upper[i]));
  let residual=3*desired-x.reduce((a,b)=>a+b,0);
  while(residual) {
    const direction=Math.sign(residual);
    let best=-1;
    for(let j=0;j<3;j++){
      const next=x[j]+direction;
      if(next<lower[j] || next>upper[j])continue;
      if(best<0 || direction*(x[j]-x[best])<0)best=j;
    }
    if(best<0)break;
    x[best]+=direction;
    residual-=direction;
  }
  return [0,...x.map(v=>v*step),0];
}
ready.reference=estimate=>target(estimate+header.releaseShift,previous);
const player=require("./exit_memory.cjs");
function run(role,sample) {
  if(role && !role.pause){
    header=role;
    check(role.releaseShift===0 && previous,"Missing Ready context");
  }
  const out=player.run(role,sample);
  if(role?.pause)previous=out.idle.at(-1).issued;
  return out;
}
module.exports={run,target};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
