"use strict";
// CL1217. Learn when the first contact needs movement.
const common=require("./common_lift.cjs");
const {Joint}=require("./joint_moments.cjs");
const {check}=require("./action_identity.cjs");
const ordinary=common.coupled;
let earlier,opposite,ratio,prior,learned;
common.coupled=(...args)=>earlier?balance(...args,earlier):ordinary(...args);
const player=require("./mixed_install.cjs");
const receive=Joint.prototype.receipt,registered=common.coupled;
const {balance}=require("./first_balance.cjs");
common.coupled=registered;

function request(e,prior,opposite){
  if(!e.open || !e.last || e.count || prior==null)return;
  const at=(e.last.time-e.tick/60)*30;
  const gap=(e.open.ratio-prior)*(opposite?-1:1);
  const rate=Math.min(e.last.effort,-e.last.incoming*gap/(1+prior));
  if(at>0 && rate>0)return {at,rate,prior};
}
Joint.prototype.receipt=function(issued){
  earlier=request(this.effect,prior,opposite);
  try{return receive.call(this,issued);}finally{earlier=null;}
};
function run(role,sample){
  if(role?.commands?.length)ratio=null;
  if(role && !role.pause){
    check(typeof role.opposite==="boolean","Missing response sign");
    opposite=role.opposite;
    prior=ratio;
    learned=false;
  }
  const out=player.run(role,sample);
  if(!learned && out.effect?.ratio!=null){
    learned=true;
    ratio=out.effect.ratio;
  }
  return out;
}
module.exports={request,run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
