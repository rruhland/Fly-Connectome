"use strict";
// No contact model or policy. Reissue the original commands in one history.
const {environment}=require("./recorded_motion.cjs");
const {Recurring}=require("./repeat_settling.cjs");
const {createInterface}=require("node:readline");
createInterface({input:process.stdin}).on("line",line=>{
  const {swap,prior,offer}=JSON.parse(line);
  const data=[0,1,-1].map(sign=>{
    const tick=environment(issued=>({issued}),sign,swap,new Recurring(sign));
    prior.forEach(u=>tick(u));
    return offer.map(u=>tick(u).measured);
  });
  process.stdout.write(JSON.stringify(data)+"\n");
});
