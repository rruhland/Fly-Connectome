"use strict";
// CL747. Before the third active offer, the comparator follows the exact
// same discounted filter including decay between offers. Then stop updating.
const {readFileSync}=require("node:fs");
const {series,Surface}=require("./face_response.cjs");
const snapshot=(mode,memory)=>new Surface(mode==="frozen" && !(memory?.n>=2)?"online":mode,memory);
// The series function keys outputs by the model name. Keep the online
// trajectory as the source for all matched starts, freeze its saved state.
function compare(bouts) {
  let memory;
  const out=series(bouts);
  for(let i=0;i<bouts.length;i++) {
    const s=snapshot("frozen",memory);
    const {Forecast}=require("./face_response.cjs");
    const learner=new Forecast([s]);
    bouts[i].forEach((p,j)=>{out[i][j].frozen=learner.read(p)[s.mode];});
    if(s.mode==="online") memory=s.save();
  }
  return out;
}
if(require.main===module) process.stdout.write(JSON.stringify(compare(JSON.parse(readFileSync(0,"utf8")))));
