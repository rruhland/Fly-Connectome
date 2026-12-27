"use strict";
// CL1680. Use a single fitted leaf on all arrivals.
const prior=require("./motor_recourse.cjs");
const {tree,threshold}=require("../../artifacts/cl1680_shared_opening/fit.json");
if(tree.children)throw Error("Expected one shared leaf");
const evaluate=prior.Policy.prototype.read;
prior.Policy.prototype.read=function(h,speed,ratio,body,origin,obs,low,revised){
  if(this.a===null)this.a=tree.a;
  if(revised && this.b===null)this.b=tree.b[Number(ratio>threshold)];
  return evaluate.call(this,h,speed,ratio,body,origin,obs,low,revised);
};
module.exports=prior;
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(prior.run(role,sample))+"\n");
});
