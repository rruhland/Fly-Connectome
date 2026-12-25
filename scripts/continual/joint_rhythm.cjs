"use strict";
// CL1113. Simulator worker. The training loop sends only practice rows.
const {plant}=require("./recall_plant.cjs");
const {targets,simulate}=require("./cycle_reach.cjs");
const {check}=require("./action_identity.cjs");
function grade({rows,patterns,sign,alternate,commands}){
  const origin=rows[0].origin;
  check(rows.every(r=>r.origin.every((x,i)=>x===origin[i])),"Multiple start poses");
  const create=()=>plant(issued=>({issued}),sign,alternate);
  if(commands){
    return rows.map(r=>{
      const tick=create();
      for(let k=0;k<r.cut;k++)tick(commands[k]);
      return targets(origin,patterns[r.index]).map(u=>tick(u).steps);
    });
  }
  return patterns.map(p=>{
    const tick=create();
    for(let j=0;j<16;j++)tick(origin);
    const tape=targets(origin,p).map(u=>tick(u).steps);
    return rows.map(r=>simulate(r,tape));
  });
}
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  process.stdout.write(JSON.stringify(grade(JSON.parse(line)))+"\n");
});
