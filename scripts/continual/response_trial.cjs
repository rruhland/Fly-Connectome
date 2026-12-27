"use strict";
// CL1693. Read response memory at activation, keep the current rate feedback.
const base=require("./shared_opening.cjs");
const signed=require("../../artifacts/cl1692_response_drive/signed.json");
const size=require("../../artifacts/cl1692_response_drive/size.json");
const mode=process.env.CL1693;
if(!["signed","erase","size","reverse","fixed","reset"].includes(mode))throw Error("Missing trial role");

function read(body,mode){
  const {prior}=signed;
  const d=((body[0]-body[1])-(prior[0]-prior[1]))/.45;
  const r=Math.max(-1,Math.min(1,d));
  return mode==="reverse"?-r:mode==="erase"?0:r;
}
function correct(h,r,mode){
  const w=mode==="size"?size.weights[0]:signed.weights[Number(r<0)];
  const a=signed.centers.map(t=>Math.exp(-.5*((h-t)/1.6)**2));
  return Math.abs(r)*a.reduce((s,v,j)=>s+v*w[j],0)/Math.max(1,a.reduce((s,v)=>s+v,0));
}
const prior=base.Policy.prototype.read;
base.Policy.prototype.read=function(h,speed,ratio,body,origin,obs,low,revised){
  if(this.a===null)this.response=read(body,mode);
  const extra=prior.call(this,h,speed,ratio,body,origin,obs,low,revised);
  return extra+(revised && ratio>.71 && h<=0 ? correct(h,this.response,mode) : 0);
};
module.exports={read,correct};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(base.run(role,sample))+"\n");
});
