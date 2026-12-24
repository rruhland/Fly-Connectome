"use strict";
// CL898. Calibration only in the simulated CL833 plant. Preserve its state.
const {limitWrite,step}=require("./execution_memory.cjs");
const {pose,ready,degrees}=require("./delayed_contacts.cjs");
const drive=require("./drive_gain.cjs");
const plant=drive.plant;

const path=[[0,0,0],[-19,29,29],[-32,0,26],[19,-29,-29],[32,0,-26],[0,0,0]];
const hold=[10,41,72,111,142,180];
function request(i,previous){
  const k=hold.findIndex(t=>t>i);
  if(k===0)return previous;
  const duration=[0,12,12,20,12,12][k];
  const x=Math.min(1,(i-hold[k-1]+1)/duration);
  const q=path[k].map((v,j)=>step*(path[k-1][j]+(v-path[k-1][j])*x*x*(3-2*x)));
  return limitWrite([0,...q,0],previous);
}
function begin(sign,policy){
  let index=0,prev=[0,0,0,0,0];
  const tick=plant((obs,q)=>{
    if(index===hold.at(-1))return policy(obs,q);
    prev=request(index++,prev);
    return {issued:prev};
  },sign,true,1);
  const trace=Array.from({length:hold.at(-1)},()=>tick(null));
  const sensors=hold.map(t=>{
    const q=trace[t-1].measured.map(x=>Math.round(x/step));
    const position=pose(ready.map((v,j)=>v+q[j]*step/degrees)).slice(0,3);
    return {q,position};
  });
  return {tick,data:{trace,sensors,hold}};
}
if(process.argv[2]==="capture"){
  process.stdout.write(JSON.stringify(begin(+process.argv[3],null).data));
}else{
  // CL833 constructs the actuator after it receives the estimated angle.
  // Replay the same prefix before the very first leveling write.
  drive.plant=(policy,sign,reduced,direction)=>{
    if(!reduced||direction!==1)throw new Error("Unexpected actuator");
    return begin(sign,policy).tick;
  };
  require("./body_level.cjs").listen(1);
}
