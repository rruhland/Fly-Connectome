"use strict";
// CL1157. Use the estimated starting orientation inside existing simulated limits.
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
let bias,previous,room;
function target(estimate,shift,u,wide) {
  const last=u.slice(1,4).map(v=>Math.round(v/step));
  const limit=wide?18:11;
  const lo=Math.max(-limit,...last.map(v=>v-45));
  const hi=Math.min(limit,...last.map(v=>v+45));
  check(lo<=-11 && hi>=11,"Previous posture outside motor limits");
  const value=step*clamp(Math.round(-(estimate+shift)/(3*step)),lo,hi);
  return [0,value,value,value,0];
}
ready.reference=estimate=>target(estimate,bias,previous,room);
const player=require("./exit_memory.cjs");
function run(role,sample) {
  if(role && !role.pause) {
    bias=role.releaseShift;
    room=role.room;
    check(typeof room==="boolean","Missing posture choice");
    check(Number.isFinite(bias) && previous,"Missing preparation history");
  }
  const out=player.run(role,sample);
  if(role?.pause)previous=out.idle.at(-1).issued;
  if(out.opening)check(Number.isFinite(out.opening.ratio),"Missing optical prior");
  if(out.readout)check(out.readout.offset===0,"Unexpected pitch correction");
  return out;
}
module.exports={run,target};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
