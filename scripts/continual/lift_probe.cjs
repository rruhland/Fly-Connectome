"use strict";
// CL871. Signed paired variation of an existing action. No access to impact.
const {check,dot,add}=require("./action_identity.cjs");
const {lever}=require("./face_response.cjs");
const {listen}=require("./response_controls.cjs");
const {create}=require("./rebound_power.cjs");

function adjust(change,sign) {
  check(sign===1 || sign===-1,"Missing paired intervention");
  return add(change,lever,sign*.5*dot(change,lever)/dot(lever,lever));
}

function probe(config) {
  const sign=config.method==="more"?1:-1;
  check(["less","more"].includes(config.method) && config.memory===null,"Invalid probe");
  return create({...config,method:"plain"},control=>{
    const read=control.readout;
    control.readout=(...args)=>{
      const out=read(...args);
      if(control.effect.count || !control.effect.open) return out;
      return {...out,originalChange:out.change,change:adjust(out.change,sign)};
    };
  });
}
module.exports={adjust,probe};
if(require.main===module) listen(probe);
