"use strict";
// CL1173. Avoid a pitch reversal driven only by an expired forecast.
const player=require("./remount_play.cjs");
const {Flight}=require("./first_flight.cjs");
const {Joint}=require("./joint_moments.cjs");
const receipt=Flight.prototype.receipt;
function defer(last,previous,candidate) {
  return (candidate-last)*previous<0?last:candidate;
}
Flight.prototype.receipt=function(issued) {
  if(this instanceof Joint) {
    if(this.hadReadout && !this.note) {
      this.tracks.forEach((track,j)=>{
        const last=this.learner.sent[j+1];
        issued[j+1]=defer(last,track.inputs[1],issued[j+1]);
        // The Joint has just accepted the proposed change into tap zero.
        track.inputs[0]=issued[j+1]-last;
      });
    }
    this.hadReadout=!!this.note;
  }
  return receipt.call(this,issued);
};
module.exports={defer};
if(require.main===module)require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
  const {role,sample}=JSON.parse(line);
  process.stdout.write(JSON.stringify(player.run(role,sample))+"\n");
});
