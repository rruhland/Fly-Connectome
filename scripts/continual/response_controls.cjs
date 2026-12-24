"use strict";
// CL851. Replace only the measured-response information used for pitch.
const {createInterface}=require("node:readline");
const {create}=require("./first_desk.cjs");
const {check}=require("./action_identity.cjs");
const {solve,accumulate,dot}=require("./desk_response.cjs");

function install(control,variant,template) {
  if(variant==="carry" || variant==="frozen") return;
  if(variant==="rotate") {
    const read=control.readout;
    control.readout=(w,...args)=>{
      const used=w.slice(1).concat([w[0]]);
      return {...read(used,...args),used};
    };
    return;
  }
  check(["fixed","confidence"].includes(variant),"Unexpected test");
  control.tracks.forEach((m,i)=>{
    const expected=template[i];
    check(expected.length===8 && expected.every(Number.isFinite),"Bad response");
    if(variant==="fixed") {
      m.weights=expected.slice();
      m.observe=()=>{};
      return;
    }
    let seen=false;
    m.observe=()=>{
      if(seen) {
        // Same Gram increment, response target generated from previous practice.
        accumulate(m.A,m.b,m.inputs,dot(m.inputs,expected));
        m.weights=solve(m.A,m.b);
      }
      seen=true;
    };
  });
}

function arm(header,configure=install) {
  let value=null;
  const {origin,prep,tick}=create(header,control=>{
    configure(control,header.variant,header.template);
    const e=control.effect;
    const observe=e.observe.bind(e);
    e.observe=(now,q,fit)=>{
      if(fit) fit.time+=1/30-value;
      return observe(now,q,fit);
    };
  });
  return {origin,prep,tick:sample=>{
    if(value===null) {
      check(sample.delay>=.02 && sample.delay<=.08,"Missing public delay");
      value=sample.delay;
    } else check(sample.delay===undefined,"Repeated delivery");
    return tick(sample);
  }};
}

function listen(factory) {
  let state;
  createInterface({input:process.stdin}).on("line",line=>{
    const {role,sample}=JSON.parse(line);
    if(role) state=factory(role);
    process.stdout.write(JSON.stringify(role?{origin:state.origin,prep:state.prep}:state.tick(sample))+"\n");
  });
}
module.exports={install,arm,listen};
if(require.main===module) listen(arm);
