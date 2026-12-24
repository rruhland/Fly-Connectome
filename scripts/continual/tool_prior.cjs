"use strict";
// CL759. Initialize the displacement regression at the average table response.
const {readFileSync}=require("node:fs");
const {Surface}=require("./face_response.cjs");
const {conditional}=require("./face_policy.cjs");
const {policy}=require("./shaft_control.cjs");
const {listen,wrap}=require("./lift_interval.cjs");
const {check,minus,scale}=require("./action_identity.cjs");
const {ready,degrees}=require("./delayed_contacts.cjs");
const bank=JSON.parse(readFileSync("artifacts/cl758_table_tool/prior.json","utf8"));
const prior=bank[0].map((_,j)=>bank.reduce((s,b)=>s+b[j],0)/bank.length);

function build(role) {
  if(role==="drift") return policy("drift");
  check(["mean","fresh","online","broken"].includes(role),"Unknown controller");
  const surface=new Surface(role==="mean"?"encoder":role==="broken"?"broken":"reset");
  if(role!=="fresh") {
    surface.b=scale(prior,36);
    surface.update();
  }
  const act=policy("drift",conditional.bind(null,surface));
  return (obs,q)=>{
    surface.add(obs.now,scale(minus(q,ready),degrees).slice(1,4),obs.frames);
    return {...act(obs,q),coef:surface.coef};
  };
}
module.exports={build,prior};
if(require.main===module) listen(({role,sign,swap})=>wrap(build(role),sign,swap));
