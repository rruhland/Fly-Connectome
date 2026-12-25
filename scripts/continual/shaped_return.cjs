"use strict";
// CL1051. Evaluator only. Fork at each independent empty return.
const {plant}=require("./recall_plant.cjs");
const {update}=require("./return_motion.cjs");
const {ready,degrees}=require("./delayed_contacts.cjs");
const {quantize,step,clamp}=require("./execution_memory.cjs");
const {check,minus,scale}=require("./action_identity.cjs");

function shaper({gain,w,d}){
  const lag=Math.round(Math.PI*30/w);
  const a=Math.exp(-lag*d/30);
  return {lag,weight:gain*a/(1+a)};
}
function response(origin,last,filters){
  const history=[last];
  return (i,q)=>{
    const u=update("coordinated",origin,history.at(-1),q);
    history.push(u);
    last=u.map((v,j)=>{
      const mix=filters.reduce((s,{lag,weight})=>
        s+weight*(history[Math.max(0,i+1-lag)][j]-v),0)/(filters.length||1);
      const spare=(29-i)*2*step;
      const nearest=clamp(quantize(v+mix),origin[j]-spare,origin[j]+spare);
      return clamp(nearest,last[j]-2*step,last[j]+2*step);
    });
    return last;
  };
}

function compare({commands,sign,alternate,cuts,models,g}){
  const filters=models.map(shaper);
  const roles={original:[],own:[filters[g]],rotated:[filters[(g+2)%4]],average:filters};
  return cuts.map(({index,origin})=>Object.fromEntries(Object.entries(roles).map(([name,bank])=>{
    const move=response(origin,commands[index-1],bank);
    const run=plant((msg,q)=>{
      const encoder=scale(minus(q,ready),degrees).map(quantize);
      const issued=msg.u??(msg.i<30?move(msg.i,encoder):origin);
      return {issued,encoder};
    },sign,alternate);
    for(let j=0;j<index;j++) run({u:commands[j]});
    const seq=Array.from({length:34},(_,i)=>run({i}));
    check(seq[29].issued.every((x,k)=>x===origin[k]),"Unfinished movement");
    return [name,seq];
  })));
}
module.exports={shaper,response};
if(require.main===module) require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  process.stdout.write(JSON.stringify(compare(JSON.parse(line)))+"\n");
});
