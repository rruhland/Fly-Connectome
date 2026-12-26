"use strict";
// CL1170. Limit travel during preparation to the available one-count exchanges.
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
function target(estimate,u,room) {
  const last=u.slice(1,4).map(v=>Math.round(v/step));
  const cap=room?26:18;
  const lo=Math.max(-cap,...last.map(v=>v-30));
  const hi=Math.min(cap,...last.map(v=>v+30));
  const desired=Math.max(-cap,Math.min(cap,Math.round(-estimate/(3*step))));
  if(lo>hi)return [0,...last.map(v=>step*Math.max(v-30,Math.min(v+30,desired))),0];
  const value=step*Math.max(lo,Math.min(hi,desired));
  return [0,value,value,value,0];
}
ready.reference=estimate=>target(estimate+header.releaseShift,previous,header.room);
const player=require("./exit_memory.cjs");
function run(role,sample) {
  if(role && !role.pause)header=role;
  const out=player.run(role,sample);
  if(role?.pause)previous=out.idle.at(-1).issued;
  return out;
}
module.exports={run,target};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
