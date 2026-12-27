"use strict";
// CL1750. First-offer transfer. Install only the state inferred during preparation.
require("./plant_switch.cjs").install(JSON.parse(process.env.CL1709_PLANT));
const Module=require("node:module");
const load=Module.prototype.require;
let profile,body,actor,fixed=false;
Module.prototype.require=function(name){
  const value=load.call(this,name);
  if(name!=="./position_response.cjs"||!this.filename.endsWith("/stopping_play.cjs"))return value;
  return {...value,Observer:class extends value.Observer{
    constructor(...args){
      super(...args);
      profile=this;
    }
    observe(q,update){
      return super.observe(q,update&&!fixed);
    }
  }};
};
try{actor=require("./shared_opening.cjs");}
finally{Module.prototype.require=load;}
function run(role,sample){
  if(role&&!role.pause)body=role.local.response;
  if(sample?.fromReady){
    const {state,freeze}=sample.fromReady;
    if(!profile||profile.last!==null||state.length!==600||!state.every(Number.isFinite))
      throw Error("Bad preparation");
    profile.w=state.slice(0,24);
    profile.P=Array.from({length:24},(_,j)=>state.slice(24+24*j,48+24*j));
    fixed=freeze;
    for(let k=0;k<3;++k)body[k]=profile.read(k).slice(0,3).reduce((s,x)=>s+x,0);
    delete sample.fromReady;
  }
  return actor.run(role,sample);
}
module.exports={run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
