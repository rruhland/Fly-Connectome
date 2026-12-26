"use strict";
// Simulation only. Replace the transient before computing any new motion.
const {Plant}=require("./lag_probe.cjs");
const {fits}=require("../../artifacts/cl1271_response_shape/results.json");
const g=fits.elbow[1];
function install(){
  const advance=Plant.prototype.advance;
  Plant.prototype.advance=function(sent){
    if(this.family==="curve"&&!this.steps.length){
      if(g.at(-1)!==fits.original[1].at(-1))throw Error("Changed steady response");
      this.response[1]=g.map(v=>v/g.at(-1));
    }
    return advance.call(this,sent);
  };
}
module.exports={install};
if(require.main===module){
  install();
  const {plant}=require("./recall_plant.cjs");
  const alternate=process.argv[2]==="alternate";
  require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
    const u=JSON.parse(line);
    const run=sign=>{
      const tick=plant(issued=>({issued}),sign,alternate);
      return u.map(command=>tick(command).measured);
    };
    process.stdout.write(JSON.stringify({quiet:run(0),plus:run(1),minus:run(-1)})+"\n");
  });
}
