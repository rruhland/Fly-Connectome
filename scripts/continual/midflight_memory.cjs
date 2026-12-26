"use strict";
// CL1459. Update after a receipt. Both pitch heads share the same response.
const player=require("./renew_motion.cjs");
const {Observer}=require("./position_response.cjs");
const initial=require("../../artifacts/cl952_body_recheck/priors.json").broad;
function reader(){
  let profile,body,origin;
  return (role,sample)=>{
    if(role&&!role.pause){
      if(!profile){
        const w=role.generic?[0,.25,.5,.25,0,0,0,0]:null;
        profile=new Observer(w?{...initial,mean:[...w,...w,...w]}:initial,false);
      }
      profile.reset();
      body=role.local.response;
    }
    const out=player.run(role,sample);
    if(role&&!role.pause)origin=out.origin.slice(1,4);
    if(!sample||!out.started)return out;
    // Preserve the model input at issue time in the log before learning.
    const choice=out.choice?{...out.choice,body:body.slice()}:null;
    profile.observe(out.encoder);
    profile.accept(out.issued.slice(1,4).map((x,i)=>x-origin[i]));
    body.forEach((_,i)=>{body[i]=profile.read(i).slice(0,3).reduce((s,x)=>s+x,0);});
    return {...out,choice};
  };
}
module.exports={reader};
if(require.main===module){
  const act=reader();
  require("node:readline").createInterface({input:process.stdin}).on("line",line=>{
    const {role,sample}=JSON.parse(line);
    process.stdout.write(JSON.stringify(act(role,sample))+"\n");
  });
}
