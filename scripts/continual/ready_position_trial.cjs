"use strict";
// CL1705. Initialize the same incremental observer from public Ready receipts.
const Module=require("node:module");
const load=Module.prototype.require;
let target,actor;
Module.prototype.require=function(name){
  const value=load.call(this,name);
  if(name!=="./position_response.cjs"||!this.filename.endsWith("/stopping_play.cjs"))return value;
  return {...value,Observer:class extends value.Observer{
    constructor(...args){
      super(...args);
      target=this;
    }
  }};
};
try {actor=require("./shared_opening.cjs");}
finally {Module.prototype.require=load;}
function run(role,sample){
  if(sample?.readyEstimate){
    if(!target || target.last!==null || sample.readyEstimate.length!==24 ||
       !sample.readyEstimate.every(Number.isFinite))throw Error("Invalid initial estimate");
    target.w=sample.readyEstimate.slice();
    delete sample.readyEstimate;
  }
  return actor.run(role,sample);
}
module.exports={run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
