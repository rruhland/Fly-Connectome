"use strict";
// CL842. The estimator sends a distribution only after Ready has completed.
const {createInterface}=require("node:readline");
const {create}=require("./first_desk.cjs");
const {Surface}=require("./face_response.cjs");
const {coupled}=require("./common_lift.cjs");
const {check}=require("./action_identity.cjs");
const bank=require("../../artifacts/cl758_table_tool/prior.json");

function prepare(header) {
  const live=new Surface("encoder");
  let filters=null,initialized=false;
  function configure(control) {
    const before=control.before.bind(control);
    control.before=(action,q)=>{
      before(action,q);
      // Only active reads enter Joint.before. Inactive history is stationary
      // after CL834 preparation. Missing earlier changes are taken as zero.
      live.add(live.z.length/30,control.angle,[]);
    };
    const base=control.readout;
    control.readout=(w,history,angle,h,pitch,speed)=>{
      const a=base(w,history,angle,h,pitch,speed);
      if(!filters) return a;
      return {...a,...coupled(live,filters,w,history,angle,h,a.aim,a.demand)};
    };
  }
  const {origin,prep,tick}=create(header,configure);
  return {origin,prep,tick:sample=>{
    if(!initialized) {
      const ids=sample.calibration;
      check(Array.isArray(ids) && (ids.length===0 || (ids.length===2 &&
        ids[0]!==ids[1] && ids.every(i=>Number.isInteger(i)&&bank[i]))),"Missing calibration");
      if(ids.length) filters=ids.map(i=>bank[i]);
      initialized=true;
    } else check(sample.calibration===undefined,"Duplicate calibration");
    return tick(sample);
  }};
}

module.exports={prepare};
if(require.main===module) {
  let state;
  createInterface({input:process.stdin}).on("line",line=>{
    const {role,sample}=JSON.parse(line);
    if(role) state=prepare(role);
    process.stdout.write(JSON.stringify(role?{origin:state.origin,prep:state.prep}:state.tick(sample))+"\n");
  });
}
