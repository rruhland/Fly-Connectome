"use strict";
// CL1638. Feed a real forecast to the flight observer during the additional
// waiting interval. The action policy still sees the stricter permission.
const source=require("./exposure_motor.cjs");
const policy=source.policy;
let active,info;
source.policy=function(role,effect,forecast,recover){
  const observe=effect.observe.bind(effect);
  let last;
  effect.observe=(now,q,fit)=>{
    if(!active)return observe(now,q,fit);
    if(fit)throw Error("Already permitted");
    info=last?{time:last.time,down:last.velocity[2]}:null;
    return observe(now,q,last);
  };
  const step=policy(role,effect,recent=>last=forecast(recent),recover);
  return (obs,q)=>{
    last=null;
    if(active&&obs.allowed)throw Error("Not waiting");
    return step(obs,q);
  };
};
const held=require("./waiting_flight.cjs");
let previous;
function run(header,sample){
  if(header){
    previous=false;
    return held.run(header,sample);
  }
  const obs=sample.obs??sample;
  active=obs.allowed&&!previous;
  previous=obs.allowed;
  info=null;
  const result=held.run(null,sample);
  if(active&&result.started)throw Error("Early command");
  return {...result,prepared:info};
}
module.exports={run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
