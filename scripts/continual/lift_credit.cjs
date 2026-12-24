"use strict";
// CL891. Isolate bounded-response conditioning before vs after observed rebound.
const {check}=require("./action_identity.cjs");
const {listen}=require("./response_controls.cjs");
const {create,bound}=require("./rebound_power.cjs");

function actor(header) {
  check(["early","late"].includes(header.method) && header.memory===null,"Unknown arm");
  return create({...header,method:"plain"},control=>{
    const read=control.readout;
    control.readout=(...args)=>{
      const out=read(...args);
      const enabled=(header.method==="early")===(control.effect.count===0);
      return enabled?bound(args[0],args[3],out):out;
    };
  });
}
module.exports={actor};
if(require.main===module) listen(actor);
