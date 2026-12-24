"use strict";
// CL850. Replay two response fits against one archived stream at a time.
const {readFileSync}=require("node:fs");
const {Motion}=require("./motion_credit.cjs");
const {coupled}=require("./common_lift.cjs");
const {Surface}=require("./face_response.cjs");
const {limitWrite}=require("./execution_memory.cjs");
const {ready,degrees}=require("./delayed_contacts.cjs");
const {add,arr,check,dot,encoder,minus,scale}=require("./action_identity.cjs");
const bank=require("../../artifacts/cl758_table_tool/prior.json");

const pitch=q=>q.slice(1,4);
const close=(x,y)=>check(x.length===y.length && x.every((v,i)=>Math.abs(v-y[i])<1e-10),"Readout mismatch");
function angles(t,origin) {
  const sensed=encoder(add(ready,t.measured,1/degrees));
  return pitch(scale(minus(add(sensed,origin,-1/degrees),ready),degrees));
}

function audit({role,origin,trace}) {
  const surface=new Surface("encoder");
  const models={fit:arr(3,()=>new Motion()),prior:arr(3,()=>new Motion())};
  let previous=origin, last=null;
  const rows=[];
  for(const t of trace) {
    const q=angles(t,origin);
    surface.add(t.i/30,q,[]);
    const u=pitch(minus(t.issued,previous));
    const enabled=t.started && !t.stopped;
    const row={i:t.i,enabled,stop:t.stopped,q,u,measured:pitch(t.measured),
               repeat:last?minus(q,last):[0,0,0]};
    for(const [name,tracks] of Object.entries(models)) {
      if(enabled) tracks.forEach((m,i)=>m.observe(q[i],name==="fit"));
      if(t.readout && name===(role==="carry"?"fit":"prior")) {
        const r=t.readout;
        const weights=tracks.map(m=>m.weights);
        close(weights.flat(),r.weights.flat());
        const out=coupled(surface,bank,weights,tracks.map(m=>m.inputs),q,r.h,r.aim,r.demand);
        close(out.change,r.change);
        close(out.pending,r.pending);
        const old=pitch(minus(previous,origin));
        const target=limitWrite(add(old,out.change),old);
        close(limitWrite(add(target,pitch(origin)),pitch(previous)),pitch(t.issued));
      }
      if(t.started) {
        tracks.forEach((m,i)=>m.accept(u[i]));
        row[name]=tracks.map(m=>dot(m.weights,m.inputs));
      }
    }
    if(!t.started) close(u,[0,0,0]);
    rows.push(row);
    previous=t.issued;
    last=q;
  }
  return rows;
}

if(require.main===module) {
  const data=JSON.parse(readFileSync(0,"utf8"));
  process.stdout.write(JSON.stringify(data.map(audit)));
}
module.exports={audit};
