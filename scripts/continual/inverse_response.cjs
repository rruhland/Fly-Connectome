"use strict";
// CL1076. Apply a learned linear readout to a known reference.
const {plant}=require("./recall_plant.cjs");
const {limitWrite}=require("./execution_memory.cjs");
const center=require("./table_reach.cjs");

function apply(goal,t,axis,filter){
  let aim=0;
  for(let i=0;i<filter.length;i++){
    const k=t+7-i;
    if(k>=0)aim+=filter[i]*goal[Math.min(k,goal.length-1)][axis];
  }
  return aim;
}

function simulate(goal,arm,readout) {
  let prev=[0,0,0];
  const u=[],q=[];
  const tick=plant(t=>{
    const next=readout.map((f,j)=>apply(goal,t,j,f));
    prev=limitWrite(next,prev);
    u.push(prev);
    return {issued:[0,...prev,0]};
  },arm.sign,arm.alternate);
  for(let t=0;t<=goal.length;t++)q.push(tick(Math.min(t,goal.length-1)).measured.slice(1,4));
  u.pop();
  return {u,q};
}

function experiment({targets,arms}){
  return arms.map(arm=>targets.map(goal=>{
    const output={center:center.act(goal,arm.alternate,arm.sign,arm.posterior,"frozen")};
    for(const [k,filters] of Object.entries(arm.filters))output[k]=simulate(goal,arm,filters);
    return output;
  }));
}
module.exports={apply,experiment};
if(require.main===module){
  const trials=experiment(JSON.parse(require("node:fs").readFileSync(0,"utf8")));
  process.stdout.write(JSON.stringify({trials,files:Object.keys(require.cache),node:process.version}));
}
