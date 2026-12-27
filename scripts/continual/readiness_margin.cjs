"use strict";
// Replay each full history once through the actual changing plant.
// The caller only forks at the end of the initial stationary segment.
require("./plant_switch.cjs").install(JSON.parse(process.env.CL1709_PLANT));
const {plant}=require("./recall_plant.cjs");
const {alternate,sign,rows}=JSON.parse(require("node:fs").readFileSync(0,"utf8"));
const actual=plant(issued=>({issued}),sign,alternate);
const output=rows.map(({before,commands,edits})=>{
  const tape=before.concat(commands).map(u=>actual(u));
  if(edits.length!==1 || edits[0].cut!==16 || edits[0].options.length!==1)
    throw Error("Expected one archived read");
  return {tape:tape.map(({measured,steps})=>({measured,steps})),
          variants:[[tape[before.length+16].steps]]};
});
process.stdout.write(require("node:zlib").gzipSync(JSON.stringify(output)));
