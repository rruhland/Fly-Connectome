"use strict";
// CL1709. Simulator-only switch after a settled pause. The actuator sees the
// schedule. No model or scheduling information is sent to the controller.
function install(curves) {
  if(curves.length!==2 || curves.some(a=>a.length!==3 || a.some(
    r=>r.length!==9 || r.at(-1)!==1 || !r.every(Number.isFinite))))throw Error("Bad response");
  const {Plant}=require("./lag_probe.cjs");
  require("./elbow_actuator.cjs").install=()=>{};
  const advance=Plant.prototype.advance;
  Plant.prototype.advance=function(sent){
    const n=this.steps.length;
    if(this.family==="curve" && (n===0 || n===301 || n===591)){
      if(this.steps.slice(0,9).some(r=>r.some(x=>Math.abs(x)>1e-10)))
        throw Error("Unsettled switch");
      this.response=curves[Number(n===301)];
    }
    return advance.call(this,sent);
  };
}
module.exports={install};
if(require.main===module){
  install(JSON.parse(process.env.CL1709_PLANT));
  const player=require("./shared_opening.cjs");
  require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
    const {role,sample}=JSON.parse(line);
    process.stdout.write(JSON.stringify(player.run(role,sample))+"\n");
  });
}
