"use strict";
// Evaluator only. Timing variation is independent of the observations sent to the player.
function install(){
  const {Plant}=require("./lag_probe.cjs");
  const curves=require("../../artifacts/cl1271_response_shape/results.json").fits.elbow;
  const lag=Number(process.env.CL1383_LAG);
  if(!Number.isFinite(lag)||Math.abs(lag)>1)throw Error("Invalid transient");
  const rows=curves.map(g=>g.map((v,i)=>{
    if(i===g.length-1)return 1;
    const offset=i-lag,j=Math.floor(offset),f=offset-j;
    return ((1-f)*(g[j]??0)+f*g[j+1])/g.at(-1);
  }));
  const advance=Plant.prototype.advance;
  Plant.prototype.advance=function(sent){
    if(this.family==="curve"&&!this.steps.length)this.response=rows;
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
