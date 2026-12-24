"use strict";
// CL780. The recorder drives the same five-joint references under five
// responses. No actor is present. Every command is held exactly as logged.
const {environment,Residual}=require("./recorded_motion.cjs");
const {Recurring}=require("./repeat_settling.cjs");
const {listen}=require("./lift_interval.cjs");

if(require.main===module) listen(({sign,repeat,swap})=>{
  const stress=repeat?new Recurring(sign):new Residual(sign);
  const step=environment(issued=>({issued}),sign,swap,stress);
  return issued=>({...step(issued),events:repeat?stress.events.length:Number(stress.onset!==null)});
});
