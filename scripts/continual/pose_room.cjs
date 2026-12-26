"use strict";
// CL1155. Use the estimated starting orientation inside existing simulated limits.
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
let bias,previous;
function target(estimate,shift,u) {
  const last=u.slice(1,4).map(v=>Math.round(v/step));
  const lo=Math.max(-18,...last.map(v=>v-30));
  const hi=Math.min(18,...last.map(v=>v+30));
  const target=clamp(Math.round(-(estimate+shift)/(3*step)),-18,18);
  // A previously split pose can span over 60 counts. Move each axis
  // independently toward the same goal if the intervals do not intersect.
  if(lo>hi)return [0,...last.map(x=>step*clamp(target,x-30,x+30)),0];
  const value=step*clamp(target,lo,hi);
  return [0,value,value,value,0];
}
ready.reference=estimate=>target(estimate,bias,previous);
const player=require("./exit_memory.cjs");
function run(role,sample) {
  if(role && !role.pause) {
    bias=role.releaseShift;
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
