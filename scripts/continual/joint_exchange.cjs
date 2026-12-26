"use strict";
// CL1220. Change only which joint parameters are applied on the active read.
const player=require("./response_return.cjs");
const {Observer}=require("./position_response.cjs");
const {check,dot}=require("./action_identity.cjs");
const observe=Observer.prototype.observe;
let scope,bank,initial,delayed;
Observer.prototype.observe=function(q,update){
  bank=this;
  if(!delayed)return observe.call(this,q,update);
  check(scope==="between" && update,"Unexpected delayed read");
  const frozen=this.w;
  const pred=[0,1,2].map(j=>dot(this.read(j),this.u.slice(0,8).map((u,i)=>u[j]-this.u[i+1][j])));
  this.w=delayed;
  observe.call(this,q,update);
  this.w=frozen;
  return pred;
};
function run(role,sample){
  if(role?.pause){
    if(delayed)bank.w=delayed;
    delayed=null;
    if(role.commands.length){
      scope=role.scope;
      check(["restart","between"].includes(scope),"Missing update scope");
      bank=initial=null;
    }
  }
  const out=player.run(role,sample);
  if(role && !role.pause){
    check(bank && !bank.position,"Missing joint observer");
    if(scope==="restart"){
      initial??={w:bank.w.slice(),P:bank.P.map(row=>row.slice())};
      bank.w=initial.w.slice();
      bank.P=initial.P.map(row=>row.slice());
    }else{
      delayed=bank.w.slice();
    }
  }
  return out;
}
module.exports={run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
