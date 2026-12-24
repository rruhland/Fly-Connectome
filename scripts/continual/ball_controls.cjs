"use strict";
// CL790. Split receipt timing, speed demand and sign without changing the lesson.
const {createInterface}=require("node:readline");
const {actor,revise}=require("./repeated_ball.cjs");
const {wrap}=require("./lift_interval.cjs");
const {check}=require("./action_identity.cjs");

function alter(mode,raw,delta,slope) {
  const both=revise(raw,mode==="reverse"?-delta:delta,slope);
  if(mode==="time") return {...raw,time:both.time};
  if(mode==="demand") return {...both,time:raw.time};
  return both;
}
module.exports={alter};
if(require.main===module) {
  let controller,run,save;
  createInterface({input:process.stdin}).on("line",line=>{
    const {role,sample}=JSON.parse(line);
    if(role && role!=="save") {
      const mode=role.role,memory=role.memory??{n:0,value:null};
      check(["snapshot","reverse","time","demand"].includes(mode),"Missing comparison");
      controller=actor("carry",memory.value,alter.bind(null,mode));
      run=wrap(controller.run,role.sign,role.swap);
      save=()=>mode==="snapshot" && memory.n>=2 ? memory : {n:memory.n+1,value:controller.save()};
    }
    process.stdout.write(JSON.stringify(role==="save"?save():run(sample))+"\n");
  });
}
