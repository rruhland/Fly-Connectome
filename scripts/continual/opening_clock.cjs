"use strict";
// CL1027. Keep one observer across flights. Only its initial time reference changes.
const flight=require("./flight_direction.cjs");
const {check}=require("./action_identity.cjs");
const original=flight.actor;

function approach(e,delay) {
  const observe=e.observe.bind(e);
  e.observe=(now,q,fit)=>{
    if(fit && !e.open && !e.count) fit.time+=.050-delay();
    return observe(now,q,fit);
  };
}
if(require.main===module) {
  let age=null;
  flight.actor=(role,calibration,configure)=>original(role,calibration,control=>{
    configure(control);
    approach(control.effect,()=>age);
  });
  const {session}=require("./session_play.cjs");
  let send;
  require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
    let {role,sample}=JSON.parse(line);
    if(role?.commands?.length) send=session(role);
    if(role) age=null;
    if(sample) {
      if(age===null) {
        age=sample.delay;
        check(age>=.020 && age<=.080,"Missing calibration");
        sample={...sample,delay:.050};
      }
    }
    process.stdout.write(JSON.stringify(send(role,sample))+"\n");
  });
}
module.exports={approach};
