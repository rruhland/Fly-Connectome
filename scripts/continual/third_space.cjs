"use strict";
// CL1089 evaluator only. Repeat the actual actuator history before each cut.
const {plant}=require("./recall_plant.cjs");
const {limitWrite,step}=require("./execution_memory.cjs");
const {check}=require("./action_identity.cjs");
function replay({commands,origins,cuts,alternate,sign,patterns}){
  const create=()=>plant(issued=>({issued}),sign,alternate);
  const actual=create(),tape=commands.map(u=>actual(u));
  const variants=cuts.map((at,index)=>patterns.map(changes=>{
    const tick=create();
    for(let i=0;i<at;i++)tick(commands[i]);
    let u=commands[at-1];
    return changes.map((delta,j)=>{
      const old=u,origin=origins[index];
      const relative=u.map((x,i)=>x-origin[i]);
      const local=limitWrite(relative.map((x,i)=>i>=1 && i<=3?x+delta*step:x),relative);
      u=limitWrite(local.map((x,i)=>x+origin[i]),old);
      check(u.every((x,i)=>Math.abs(x-origin[i])<=34*step),"Local travel exceeded");
      const t=tick(u);
      if(!j)check(t.measured.every((v,i)=>v===tape[at].measured[i]),"Lost prefix");
      return t.steps;
    });
  }));
  return {steps:tape.map(v=>v.steps),measured:tape.map(v=>v.measured),variants};
}
module.exports={replay};
if(require.main===module)process.stdout.write(JSON.stringify(replay(JSON.parse(require("fs").readFileSync(0,"utf8")))));
