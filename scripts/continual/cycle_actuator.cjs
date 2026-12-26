"use strict";
// CL1249. Evaluator only. Interpolate physical response curves on held ticks.
// Controller calls never receive the sample index or the configuration.
const {Plant}=require("./lag_probe.cjs");
const {quantize}=require("./execution_memory.cjs");
const gain=require("../../artifacts/cl696_desk_response/results.json").gain;
const advance=Plant.prototype.advance;
function ramp(x){
  const f=Math.min(1,Math.max(0,x/10));
  return f*f*(3-2*f);
}
function mix(t){
  return ramp(t-110-3*145)-ramp(t-110-6*145);
}
function install(){
  Plant.prototype.advance=function(sent){
    if(this.family!=="curve")return advance.call(this,sent);
    const n=this.steps.length,a=mix(n+1);
    const input=sent.map((u,i)=>quantize(u/gain[this.permutation[i]].at(-1)));
    this.targets??=[];
    if(a!==(this.ratio??0)){
      // Static gain can change on an unchanged target. Preserve the history
      // of physical requests, including every request still in flight.
      if(input.some((x,j)=>x!==this.targets.at(-1)[j]))throw Error("Expected a held request");
      const curves=gain.map((row,i)=>row.map((x,k)=>(1-a)*x+a*gain[i===2?2:1-i][k]));
      this.response=curves.map(r=>r.map(x=>x/r.at(-1)));
      this.scale=this.permutation.map(j=>curves[j].at(-1));
      this.steps=this.targets.map((v,k)=>v.map((x,j)=>
        x*this.scale[j]-(this.targets[k-1]?.[j]??0)*this.scale[j])).reverse();
      this.last=this.targets.at(-1).map((v,j)=>v*this.scale[j]);
      this.ratio=a;
    }
    this.targets.push(input);
    return advance.call(this,a?input.map((x,j)=>x*this.scale[j]):sent);
  };
}
module.exports={install,mix};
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
