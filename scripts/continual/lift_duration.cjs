"use strict";
// CL1223. Average three successive velocity observations at one deadline.
const common=require("./common_lift.cjs");
const {Joint}=require("./joint_moments.cjs");
const {check}=require("./action_identity.cjs");
const gravity=-require("../../artifacts/cl666_motion_frame/results.json").symmetric[0][3];
const ordinary=common.coupled;
let mode,prior,ratio,learned,stretch;

function extend(coef){
  // Convert I + (1-z^-1)B to its three-sample trailing average.
  const out=Array(coef.length+2).fill(0);
  out[0]=-2/3;out[1]=-1/3;
  coef.forEach((v,i)=>{for(let j=0;j<3;j++)out[i+j]+=v/3;});
  return out;
}
function signal(e,mode,prior){
  if(!e.last || e.cue || e.count>1)return;
  if(!e.count && (mode==="confirmed" || !e.open || e.last.time>e.tick/60))return;
  const law=e.count?e.ratio:prior??e.open.ratio;
  const approach=e.count?-e.last.incoming:e.open.rise;
  if(law!=null && law*approach+(1+law)*common.steady<Math.sqrt(2*gravity*.16))
    return {law,approach};
}
common.coupled=(surface,filters,...rest)=>{
  if(!stretch)return ordinary(surface,filters,...rest);
  return {...ordinary(surface,filters.map(extend),...rest),stretch};
};
const player=require("./response_return.cjs");
const receive=Joint.prototype.receipt;
Joint.prototype.receipt=function(issued){
  stretch=signal(this.effect,mode,prior);
  try{return receive.call(this,issued);}finally{stretch=null;}
};
function run(role,sample){
  if(role?.commands?.length){
    mode=role.duration;
    check(["long","confirmed"].includes(mode),"Missing duration");
    ratio=null;
  }
  if(role && !role.pause){prior=ratio;learned=false;}
  const out=player.run(role,sample);
  if(!learned && out.effect?.ratio!=null){ratio=out.effect.ratio;learned=true;}
  return out;
}
module.exports={extend,signal,run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
