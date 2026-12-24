"use strict";
const {createInterface}=require("node:readline");
const {Feedback}=require("./feedback_memory.cjs");
const {Surface}=require("./face_response.cjs");
const {coupled,steady}=require("./common_lift.cjs");
const {policy}=require("./shaft_control.cjs");
const {wrap}=require("./lift_interval.cjs");
const {clamp}=require("./execution_memory.cjs");
const {ready,degrees}=require("./delayed_contacts.cjs");
const {prior}=require("./tool_prior.cjs");
const {scale,minus}=require("./action_identity.cjs");
const bank=require("../../artifacts/cl758_table_tool/prior.json");

function actor(role,memory) {
  const model=new Feedback(role,memory);
  const surface=new Surface("encoder");
  surface.coef=prior;
  const read=(w,history,angle,h,pitch,speed)=>{
    const invoke=(h,a,s)=>{
      const demand=clamp(s,-steady,steady);
      return {...coupled(surface,bank,w,history,angle,h,a,demand),demand};
    };
    return model.read(h,pitch,speed,invoke(h,pitch,speed),invoke);
  };
  const act=policy("drift",read);
  const process=(obs,q)=>{
    model.before(obs);
    surface.add(obs.now,scale(minus(q,ready),degrees).slice(1,4),[]);
    const out=act(obs,q);
    return {...out,feedback:model.after(out)};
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
