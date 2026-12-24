"use strict";
// CL896. Offline simulated calibration only, in the absence of a ball.
const {plant}=require("./drive_gain.cjs");
const {limitWrite,step}=require("./execution_memory.cjs");
const {pose,ready,degrees}=require("./delayed_contacts.cjs");

const targets={vertical:[0,-19,29,29,0],parallel:[0,32,0,-26,0]};
const hold=[10,50,105,145];
function command(mode,i,previous){
  let u=0;
  const sign=[0,1,-1,0];
  for(let k=0;k<3;k++){
    const start=hold[k],duration=k===1?30:15;
    const x=Math.min(1,Math.max(0,(i+1-start)/duration));
    u+=(sign[k+1]-sign[k])*x*x*(3-2*x);
  }
  return limitWrite(targets[mode].map(v=>v*u*step),previous);
}
function trial(mode,sign){
  let prev=ready.map(()=>0);
  const tick=plant(i=>{
    prev=command(mode,i,prev);
    return {issued:prev};
  },sign,true,1);
  const trace=Array.from({length:hold.at(-1)},(_,i)=>tick(i));
  const sensors=hold.map(t=>{
    const q=trace[t-1].measured.map(x=>Math.round(x/step));
    const position=pose(ready.map((v,j)=>v+q[j]*step/degrees)).slice(0,3);
    return {q,position};
  });
  return {trace,sensors,hold};
}
module.exports={command,trial};
if(require.main===module)process.stdout.write(JSON.stringify(trial(process.argv[2],+process.argv[3])));
