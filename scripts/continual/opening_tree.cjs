"use strict";
// CL1678. Substitute the fitted observation tree at the two public decisions.
// The direct rate equations and all online encoder updates are unchanged.
const prior=require("./motor_recourse.cjs");
const {tree,threshold}=require("../../artifacts/cl1678_opening_tree/fit.json");
function select(h,origin){
  const x=[origin.reduce((a,b)=>a+b,0)/3,h];
  let node=tree;
  while(node.children){
    if(!(node.column<x.length))throw Error("Unimplemented feature");
    node=node.children[Number(x[node.column]>node.cut)];
  }
  return node;
}
const evaluate=prior.Policy.prototype.read;
prior.Policy.prototype.read=function(h,speed,ratio,body,origin,obs,low,revised){
  if(this.a===null){
    this.leaf=select(h,origin);
    this.a=this.leaf.a;
  }
  if(revised && this.b===null)this.b=this.leaf.b[Number(ratio>threshold)];
  return evaluate.call(this,h,speed,ratio,body,origin,obs,low,revised);
};
module.exports={...prior,select};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(prior.run(role,sample))+"\n");
});
