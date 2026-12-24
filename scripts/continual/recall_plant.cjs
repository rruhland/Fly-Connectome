"use strict";
// CL854. Evaluator only. The new actuator exchanges response functions.
const {environment}=require("./recorded_motion.cjs");
const {Recurring}=require("./repeat_settling.cjs");
const gains=require("../../artifacts/cl696_desk_response/results.json").gain.map(r=>r.at(-1));
function plant(act,sign,alternate) {
  const order=alternate?[1,0,2]:[0,1,2];
  const effect=new Recurring(sign);
  effect.direction=1;
  let issued;
  const observe=effect.observe.bind(effect);
  effect.observe=i=>observe(i,issued[1]);
  const tick=environment((obs,q)=>{
    const out=act(obs,q);
    issued=out.issued;
    return {...out,issued:issued.map((v,i)=>i>0 && i<4?v*gains[order[i-1]]:v)};
  },sign,alternate,effect);
  return obs=>({...tick(obs),issued,events:effect.events.length});
}
module.exports={plant};
if(require.main===module) {
  const {createInterface}=require("node:readline");
  const alternate=process.argv[2]==="alternate";
  createInterface({input:process.stdin}).on("line",line=>{
    const u=JSON.parse(line);
    const run=sign=>{
      const tick=plant(issued=>({issued}),sign,alternate);
      return u.map(command=>tick(command).measured);
    };
    process.stdout.write(JSON.stringify({quiet:run(0),plus:run(1),minus:run(-1)})+"\n");
  });
}
