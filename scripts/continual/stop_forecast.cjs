"use strict";
// Simulator evaluator only. Reconstruct the entire prefix before each fork.
const {plant}=require("./recall_plant.cjs");
const {check}=require("./action_identity.cjs");
const {createInterface}=require("node:readline");
function replay({commands,sign,alternate,cuts}) {
  const make=()=>plant(issued=>({issued}),sign,alternate);
  const advance=make();
  const measured=commands.map(u=>advance(u).measured);
  const branches=cuts.map(i=>{
    check(i>0 && i<commands.length,"Missing command before interruption");
    const tick=make();
    for(let j=0;j<i;j++) tick(commands[j]);
    const q=Array.from({length:16},()=>tick(commands[i-1]).measured);
    check(q[0].every((v,j)=>v===measured[i][j]),"Changed start");
    return q.map(x=>x.slice(1,4));
  });
  return {measured,branches};
}
if(require.main===module) createInterface({input:process.stdin}).on("line",line=>{
  process.stdout.write(JSON.stringify(replay(JSON.parse(line)))+"\n");
});
