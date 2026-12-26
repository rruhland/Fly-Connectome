"use strict";
// The camera lesson sets the mean response. Keep the variation learned in practice.
require("./elbow_actuator.cjs").install();
const common=require("./common_lift.cjs");
const ordinary=common.coupled;
let displacement;
common.coupled=(surface,filters,...args)=>{
  const local=filters.map(row=>displacement.map((v,i)=>{
    const mean=filters.reduce((s,a)=>s+(a[i]??0),0)/filters.length;
    return v+(row[i]??0)-mean;
  }));
  const history=Object.create(surface);
  history.changes=j=>displacement.map((_,i)=>surface.at(j-i)-surface.at(j-i-1));
  return {...ordinary(history,local,...args),local:true};
};
const player=require("./compact_transfer.cjs");
require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  if(role && !role.pause){
    displacement=role.displacement;
    if(displacement.length!==30 || !displacement.every(Number.isFinite))throw Error("Missing calibration");
  }
  const out=player.run(role,sample);
  if(out.readout && !out.readout.local)throw Error("Missing tool response");
  process.stdout.write(JSON.stringify(out)+"\n");
});
