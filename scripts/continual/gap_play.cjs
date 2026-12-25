"use strict";
// CL1106. Adjust only the current pitch read. Keep the observer's own timestamps.
const {Joint}=require("./joint_moments.cjs");
const receipt=Joint.prototype.receipt;
let deadline;
Joint.prototype.receipt=function(issued){
  const e=this.effect,ask=e.count===0?e.open:e.count===1&&!e.cue?e.last:null;
  if(ask && deadline>e.tick/60 && ask.time>e.tick/60) {
    const original=ask.time;
    ask.time=deadline;
    try {
      receipt.call(this,issued);
      if(this.note)this.note.retimed={original,deadline};
    } finally {
      ask.time=original;
    }
  } else receipt.call(this,issued);
};
const player=require("./one_setup.cjs");
function run(role,sample){
  deadline=sample?.deadline;
  return player.run(role,sample);
}
module.exports={run};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(run(role,sample))+"\n");
});
