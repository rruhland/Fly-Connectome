"use strict";
// CL811. Substitute only the simulator. The unchanged actor receives no
// indicator of which perturbation, actuator or world is in use.
const {createInterface}=require("node:readline");
const phase=require("./phase_motion.cjs");
const lift=require("./lift_interval.cjs");
const original=lift.wrap;
let pattern,state;
lift.wrap=(act,sign,swap)=>phase.wrap(act,sign,swap,pattern);
const {create}=require("./learned_ready.cjs");
lift.wrap=original;

createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  if(role) {
    pattern=role.pattern;
    state=create(role);
  }
  const value=role?{origin:state.origin,prep:state.prep}:state.tick(sample);
  process.stdout.write(JSON.stringify(value)+"\n");
});
