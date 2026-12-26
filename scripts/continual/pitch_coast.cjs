"use strict";
// CL1448. The stationary reference is only an optical proxy for blade position.
const {run,reuse}=require("./renew_motion.cjs");
function slow(steps){
  return steps.map(x=>Math.sign(x)*Math.max(0,Math.abs(x)-4));
}
function reader(){
  let beyond=false;
  return (role,sample)=>{
    if(role&&!role.pause)beyond=false;
    if(sample){
      const marks=(sample.obs??sample).samples;
      if(!Array.isArray(marks))throw Error("Missing table observations " + Object.keys(sample));
      beyond ||= marks.some(p=>p&&Math.abs(p.y)>.076);
    }
    return run(role,sample,(...args)=>beyond?slow(args[5]):reuse(...args));
  };
}
module.exports={slow,reader};
if(require.main===module){
  const act=reader();
  require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
    const {role,sample}=JSON.parse(line);
    process.stdout.write(JSON.stringify(act(role,sample))+"\n");
  });
}
