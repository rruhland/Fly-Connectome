"use strict";

// CL714. Offline JSON lines adapter to the public donor and the delayed plant.
const {readFileSync}=require("node:fs");
const {gunzipSync}=require("node:zlib");
const {createInterface}=require("node:readline");
const {prior,practice,check,drive,add,scale,minus,goal,state,encoder}=require("./action_identity.cjs");
const {ready,degrees,arm,pose}=require("./delayed_contacts.cjs");
const {path}=require("./causal_impact.cjs");
const {limitWrite}=require("./execution_memory.cjs");
const {Recover}=require("./recovery.cjs");

function read(file) {
  const data=readFileSync("artifacts/"+file);
  return JSON.parse((file.endsWith(".gz")?gunzipSync(data):data).toString("utf8"));
}
const donor=prior(practice(read),read("cl651_fresh_motion/carry/live-3.json.gz"));
check(donor.n===74770 && donor.strokes===22,"Donor changed");
const optics=read("cl666_motion_frame/results.json").symmetric;
const gain=read("cl696_desk_response/results.json").gain;
const home=pose(ready).slice(0,3);

function policy(role) {
  const recovery=new Recover("proportional","original",-optics[0][3]);
  const action=drive(ready,{q:ready,visible:[0]},optics);
  let ref=ready,previous=null,lastQ=ready,old=[0,0,0,0,0],last=old,started=false;
  let tick=0,missing=0,stopped=false;
  return (sample,q)=>{
    const t=tick++*2;
    const packet=sample?[...add(home,[0,sample.y,sample.z]),0,sample.vy,sample.vz,0]:null;
    if (!started) {
      started=!!sample?.released;
      if (!started) recovery.wait(t,packet);
    }
    missing=packet?0:missing+1;
    if (started && missing>3) stopped=true;
    if (started && !stopped && role!=="hold") {
      recovery.before(action,q);
      for (let j=previous?t-1:t;j<=t;j++) {
        const s=state(previous,j%2?lastQ:q,ref);
        const response=action(j,j%2?null:packet);
        s.u=recovery.read(donor.bank,s,response);
        ref=goal(ref,s.u);
        previous=s;
      }
      const desired=scale(minus(ref,ready),degrees);
      old=limitWrite(role==="mean"?scale(add(desired,last),.5):desired,old);
      recovery.receipt(old);
      last=desired;
      lastQ=q;
    }
    return {issued:old,started,stopped};
  };
}

function episode(role) {
  const player=policy(role),motor=arm(gain,"curve",false);
  let q=ready;
  return observation=>{
    const cmd=player(observation,encoder(q));
    const after=motor(cmd.issued);
    const steps=path(motor.plant,q,after).map(p=>[p.fraction,p.gravity,
      ...minus(p.pose.slice(0,3),home),...p.pose.slice(3)]);
    const measured=scale(minus(q,ready),degrees);
    q=after;
    return {...cmd,measured,steps};
  };
}
let step;
createInterface({input:process.stdin}).on("line",line=>{
  const msg=JSON.parse(line);
  if (msg.role) step=episode(msg.role);
  process.stdout.write(JSON.stringify(step(msg.sample))+"\n");
});
