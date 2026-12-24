"use strict";
// CL951. Preload a different pitch readout into the CL902 simulator.
const flight=require("./flight_direction.cjs");
const {condition}=require("./motion_prior.cjs");
const {check}=require("./action_identity.cjs");
const {lags}=require("../../artifacts/cl951_table_receipts/prior.json");
const memory=lags.map(m=>(m[0][0]+m[1][1]+m[2][2])/3);
const role=process.env.CL904_PRIOR;
check(["table","short"].includes(role),"Unknown timing");
const correlations=memory.map((value,k)=>{
  const v=role==="table"?value:memory[1]**k;
  return [[v,0,0],[0,v,0],[0,0,v]];
});
const {actor}=flight;
flight.actor=(name,cal,configure)=>actor(name,cal,control=>{
  configure(control);
  const read=control.readout;
  control.readout=(w,history,angle,h,...args)=>{
    const base=read(w,history,angle,h,...args);
    return {...condition(correlations,w,h,history.map(m=>m[0]),base),initial:base.change};
  };
});
