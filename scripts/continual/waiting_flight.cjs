"use strict";
// CL1637. Suppress the first allowed exchange. The original observer still
// sees every sample for optical expiry. Only the vertical fit loses history.
const exposure=require("./exposure_motor.cjs");
const base=exposure.policy;
let mode,log,prior;
exposure.policy=function(role,effect,forecast=exposure.forecast,recover){
  const eligible=new WeakSet();
  const act=base(role,effect,recent=>{
    const history=mode==="cold"?recent.filter(v=>eligible.has(v)):recent;
    const fit=forecast(history);
    log.windows.push({stamps:history.map(p=>p.t),time:fit?.time??null});
    return fit;
  },recover);
  return (obs,q)=>{
    if(obs.allowed)for(const p of obs.samples)if(p)eligible.add(p);
    return act(obs,q);
  };
};
const motor=require("./stopping_play.cjs");

function run(header,sample){
  if(header){
    if(!header.pause){
      mode=header.waitMode;
      if(!["cold","warm"].includes(mode))throw Error("Unknown comparison");
      prior=false;
    }
    return motor.run(header,sample);
  }
  const obs=sample.obs??sample;
  const allowed=Boolean(obs.allowed&&prior);
  prior=Boolean(obs.allowed);
  log={allowed,windows:[]};
  const packet={...obs,allowed};
  const result=motor.run(null,sample.obs?{...sample,obs:packet}:packet);
  return {...result,waiting:log};
}
module.exports={run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
