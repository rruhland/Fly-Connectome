"use strict";
// CL1000. The simulator reads the entire previous command history. Only
// the old receipt and the new target enter an alternative return profile.
const {createInterface}=require("node:readline");
const {plant}=require("./recall_plant.cjs");
const {step,quantize}=require("./execution_memory.cjs");
const {check}=require("./action_identity.cjs");

function profile(name,old,target) {
  const delta=target.map((u,j)=>u-old[j]);
  const n=Math.max(1,Math.ceil(Math.max(...delta.map(Math.abs))/(2*step)));
  const kernel={ramp:[1],split:[.5,0,0,.5],average:[.25,.25,.25,.25]}[name];
  return Array.from({length:30},(_,i)=>{
    const amount=kernel.reduce((s,v,j)=>s+v*Math.max(0,Math.min(n,i+1-j)),0);
    return delta.map((d,k)=>quantize(old[k]+d*amount/n));
  });
}

function replay({name,past,baseline,target,sign,mechanics,count}) {
  const tick=plant(issued=>({issued}),sign,mechanics);
  const start=past.map(q=>tick(q));
  const moves=name==="original"?baseline:profile(name,past.at(-1),target);
  check(moves.at(-1).every((u,i)=>u===target[i]),"Return did not finish");
  const tail=moves.concat(Array.from({length:16},()=>target)).map(q=>tick(q));
  return {before:name==="original"?start.slice(-count):[],tail};
}
module.exports={profile};
if(require.main===module) createInterface({input:process.stdin}).on("line",line=>{
  process.stdout.write(JSON.stringify(replay(JSON.parse(line).role))+"\n");
});
