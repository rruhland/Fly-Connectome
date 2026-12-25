"use strict";
// CL1114. Replay the actual actuator to the beginning of each preparation.
const {plant}=require("./recall_plant.cjs");
const {targets,simulate}=require("./cycle_reach.cjs");
const {ready,degrees}=require("./delayed_contacts.cjs");
const {quantize}=require("./execution_memory.cjs");
const {check,minus,scale}=require("./action_identity.cjs");
const {update}=require("./return_motion.cjs");
function prepare({commands,sign,alternate,rows}){
  return rows.map(({origin,start,cut})=>{
    let last;
    const tick=plant((msg,q)=>{
      const encoder=scale(minus(q,ready),degrees).map(quantize);
      last=msg??update("coordinated",origin,last,encoder);
      return {issued:last};
    },sign,alternate);
    for(let i=0;i<start;i++)tick(commands[i]);
    const prep=Array.from({length:30},()=>tick(null));
    check(last.every((x,i)=>x===origin[i]),"Incomplete preparation");
    const hold=Array.from({length:cut-start-30},()=>tick(origin));
    return [...prep,...hold].map(x=>[x.issued,x.steps]);
  });
}
function evaluate({commands,sign,alternate,rows,patterns,chosen}){
  const results=rows.map(()=>[]);
  const origin=rows[0].origin;
  const create=()=>plant(issued=>({issued}),sign,alternate);
  for(const p of patterns){
    const tick=create();
    for(let j=0;j<16;j++)tick(origin);
    const tape=targets(origin,p).map(u=>tick(u).steps);
    rows.forEach((r,i)=>results[i].push(simulate(r,tape)));
  }
  const active=h=>h && h[0]>.05 && h[1]>=.045;
  return rows.map((r,i)=>{
    const ids=new Set([chosen]);
    for(let n=2;n<=4;n++){
      const j=results[i].findIndex(v=>v.length>=n && v.slice(1,n).every(active));
      if(j>=0)ids.add(j);
    }
    const fourth=results[i].findIndex(v=>v.length>=4 && v.slice(1,3).every(active));
    if(fourth>=0)ids.add(fourth);
    const verified={};
    for(const j of ids){
      const tick=create();
      for(let k=0;k<r.start;k++)tick(commands[k]);
      for(const u of r.prep)tick(u);
      verified[j]=targets(origin,patterns[j]).map(u=>tick(u).steps);
    }
    return {results:results[i],verified};
  });
}
const req=JSON.parse(require("fs").readFileSync(0,"utf8"));
process.stdout.write(JSON.stringify(req.patterns?evaluate(req):prepare(req)));
