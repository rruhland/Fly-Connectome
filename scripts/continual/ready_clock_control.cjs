"use strict";
// CL844. Receive only the inferred delay, after the last preparation command.
const {createInterface}=require("node:readline");
const {check}=require("./action_identity.cjs");
const {create}=require("./first_desk.cjs");

function arm(header) {
  let value=null;
  const {origin,prep,tick}=create(header,control=>{
    const e=control.effect;
    const observe=e.observe.bind(e);
    e.observe=(now,q,fit)=>{
      if(fit) fit.time+=1/30-value;
      return observe(now,q,fit);
    };
  });
  return {origin,prep,tick:sample=>{
    if(value===null) {
      check(sample.delay>=.02 && sample.delay<=.08,"Missing public delay");
      value=sample.delay;
    } else check(sample.delay===undefined,"Repeated delivery");
    return tick(sample);
  }};
}
module.exports={arm};
if(require.main===module) {
  let state;
  createInterface({input:process.stdin}).on("line",line=>{
    const {role,sample}=JSON.parse(line);
    if(role) state=arm(role);
    process.stdout.write(JSON.stringify(role?{origin:state.origin,prep:state.prep}:state.tick(sample))+"\n");
  });
}
