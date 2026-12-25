"use strict";
// CL1040 evaluator. Fork before receipt, retaining the actuator queue.
const {plant}=require("./recall_plant.cjs");
function fork({commands,indices,sign,alternate}) {
  const create=()=>plant(issued=>({issued}),sign,alternate);
  const run=create(),tape=commands.map(u=>run(u));
  const holds=indices.map(i=>{
    const tick=create();
    for(let j=0;j<i;j++) tick(commands[j]);
    return Array.from({length:18},()=>tick(commands[i-1]).steps);
  });
  return {measured:tape.map(v=>v.measured),steps:tape.map(v=>v.steps),holds};
}
require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  process.stdout.write(JSON.stringify(fork(JSON.parse(line)))+"\n");
});
