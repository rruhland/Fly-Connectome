"use strict";
// CL1033. Change a single pitch receipt and compare the first changed substep.
const {plant}=require("./recall_plant.cjs");
const {check}=require("./action_identity.cjs");

function compare({commands,indices,sign,alternate}) {
  const actuator=()=>plant(issued=>({issued}),sign,alternate);
  const tick=actuator(),tape=commands.map(v=>tick(v));
  const effects=indices.map(i=>{
    const run=actuator();
    for(let j=0;j<i;j++) run(commands[j]);
    const u=commands[i].slice();
    u.splice(1,3,...commands[i-1].slice(1,4));
    const alt=run(u);
    const start=alt.steps.findIndex((row,j)=>{
      const original=tape[i].steps[j];
      check(row[0]===original[0],"Substep time mismatch");
      return row.some((v,k)=>Math.abs(v-original[k])>1e-12);
    });
    return {at:start<0?null:alt.steps[start][0],event:alt.events!==tape[i].events};
  });
  return {effects,measured:tape.map(v=>v.measured)};
}
if(require.main===module) {
  require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
    process.stdout.write(JSON.stringify(compare(JSON.parse(line)))+"\n");
  });
}
