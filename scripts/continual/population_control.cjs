"use strict";
// CL771. Use only the causal response model to modify the direct regression.
const {createInterface}=require("node:readline");
const {Learner}=require("./response_population.cjs");
const {Surface}=require("./face_response.cjs");
const {coupled,steady}=require("./common_lift.cjs");
const {policy}=require("./shaft_control.cjs");
const {wrap}=require("./lift_interval.cjs");
const {clamp}=require("./execution_memory.cjs");
const {ready,degrees}=require("./delayed_contacts.cjs");
const {prior}=require("./tool_prior.cjs");
const {scale,minus,check}=require("./action_identity.cjs");
const bank=require("../../artifacts/cl758_table_tool/prior.json");
const table=require("../../artifacts/cl770_response_population/prior.json");

function actor(role,memory) {
  const initial=["reset","cold"].includes(role)?null:table;
  const model=new Learner(role,memory??initial);
  const surface=new Surface("encoder");
  surface.coef=prior;
  let weights;
  const read=(w,history,angle,h,pitch,speed)=>{
    const demand=clamp(speed,-steady,steady);
    check(history.every((u,i)=>u.every((v,j)=>v===model.x[i][j])),"Receipts changed");
    const ask=coupled(surface,bank,weights,history,angle,h,pitch,demand);
    return {...ask,demand};
  };
  const act=policy("drift",read);
  const process=(obs,q)=>{
    const enc=scale(minus(q,ready),degrees).slice(1,4);
    weights=model.observe(enc);
    surface.add(obs.now,enc,[]);
    const out=act(obs,q);
    // Joint.receipt fills the legacy diagnostic after the callback.
    if(out.readout) out.readout.weights=weights;
    model.accept(out.issued.slice(1,4));
    return out;
  };
  return {process,save:()=>model.save()};
}

module.exports={actor};
if(require.main===module) {
  let trial,run;
  createInterface({input:process.stdin}).on("line",line=>{
    const {role,sample}=JSON.parse(line);
    if(role && role!=="save") {
      trial=actor(role.role,role.memory);
      run=wrap(trial.process,role.sign,role.swap);
    }
    process.stdout.write(JSON.stringify(role==="save"?trial.save():run(sample))+"\n");
  });
}
