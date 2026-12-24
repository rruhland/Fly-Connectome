"use strict";
// CL799. Assisted pitch experiment. This wrapper knows the fixture angle.
const {listen,wrap}=require("./lift_interval.cjs");
const {actor}=require("./flight_direction.cjs");
const {check}=require("./action_identity.cjs");

function oracle({role,sign,swap,offset}) {
  check(["early","later"].includes(role) && Number.isFinite(offset),"Invalid assistance");
  const change=e=>role==="early" || e.count>0 ? offset:0;
  return wrap(actor("plain",change),sign,swap);
}
module.exports={oracle};
if(require.main===module) listen(oracle);
