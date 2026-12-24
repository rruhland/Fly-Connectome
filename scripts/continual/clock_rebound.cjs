"use strict";
// CL846. Keep CL835 commands, actuator scaling and fixed direction. Compare
// only the first disturbance with recurring disturbances on the same triggers.
const {createInterface}=require("node:readline");
const {plant}=require("./drive_gain.cjs");
const {environment}=require("./recorded_motion.cjs");
const {Recurring}=require("./repeat_settling.cjs");
const gain=require("../../artifacts/cl696_desk_response/results.json").gain.map(v=>v.at(-1));

function single(sign) {
  const effect=new Recurring(sign);
  effect.direction=1;
  const observe=effect.observe.bind(effect);
  let shoulder;
  effect.observe=j=>{
    if(!effect.events.length) observe(j,shoulder);
  };
  return environment(u=>{
    shoulder=u[1];
    return {issued:u.map((v,i)=>i>=1 && i<=3?v*gain[i-1]:v)};
  },sign,false,effect);
}
createInterface({input:process.stdin}).on("line",line=>{
  const commands=JSON.parse(line);
  const repeat=sign=>plant(issued=>({issued}),sign,true,1);
  const run=step=>commands.map(cmd=>step(cmd).measured);
  const out={quiet:run(repeat(0)),plus:run(repeat(1)),minus:run(repeat(-1)),
             firstPlus:run(single(1)),firstMinus:run(single(-1))};
  process.stdout.write(JSON.stringify(out)+"\n");
});
