"use strict";
const {Phase,wrap}=require("./phase_motion.cjs");
const {step,quantize}=require("./execution_memory.cjs");
const {parse}=require("./desk_response.cjs");
const {intervals,events,replay}=require("./hold_coverage.cjs");
const {windows,tally}=require("./held_timing.cjs");
const {add,check,norm,minus}=require("./action_identity.cjs");
const {readFileSync}=require("node:fs");
const {createHash}=require("node:crypto");
const {gunzipSync}=require("node:zlib");
const {execFileSync}=require("node:child_process");
const prev=require("../../artifacts/cl809_held_timing/results.json");
const root="artifacts/cl807_scene_ready";
const hashes=require("../../artifacts/cl807_scene_ready/results.json").hashes;
const hash=data=>createHash("sha256").update(data).digest("hex");
const count=x=>Math.round(x/step);
const sum=(xs,fn)=>xs.reduce((p,x)=>p+Number(fn(x)),0);
const names=["observed","quiet","phase+","phase-"];

function history() {
  const csv=execFileSync("git",["show",prev.source]);
  const model=readFileSync(prev.gainFile);
  check(hash(csv)===prev.csv_sha256 && hash(model)===prev.gain_sha256,"Changed input");
  const data=[],pairs=[];
  for(const tape of parse(csv.toString()).filter(t=>t[0].id>=51 && t[0].id!==56)) {
    const plans=[0,1,-1].map(k=>new Phase(k,false));
    const original=replay(tape,JSON.parse(model).gain,false);
    const parts=tape.map(({id,t,u,wrote,q},i)=>{
      const target=u.map(quantize);
      const estimates=plans.map(p=>{
        const y=add(p.motor.q,p.offset).map(count);
        const old=p.offset;
        p.advance(target);
        check(norm(minus(p.at(0),old))<1e-12,"Discontinuous step");
        if(norm(old)) check(norm(p.offset)===0,"Missing endpoint");
        return y;
      });
      check(norm(minus(estimates[0],original[i][0]))===0,"Control mismatch");
      return {id,t,wrote,u:target.map(count),q:[q.map(count),...estimates]};
    });
    const rows=intervals(parts);
    data.push(...events(rows));
    pairs.push(...windows(rows));
  }
  function group(rows) {
    const keys=["observed","quiet","single+","single-"];
    // CL809 has fixed model slots. Supply two unused copies at the end.
    const s=tally(rows.map(e=>({...e,models:[...e.models,0,0],turns:[...e.turns,false,false]})));
    return {n:s.n,...Object.fromEntries(names.map((k,i)=>[k,s[keys[i]]]))};
  }
  const held=data.filter(r=>r.held);
  const all=group(data),hold=group(held),late=group(held.filter(r=>r.age>=100));
  check(hold.n===180 && hold.quiet.absoluteError===prev.splits.held.quiet.absoluteError,"Wrong sample");
  const adjacent=pairs.filter(p=>p.held.every(Boolean));
  const material=adjacent.filter(p=>p.paths[0].some(x=>Math.abs(x)>=2));
  function exact(rows,i) {return sum(rows,p=>norm(minus(p.paths[i],p.paths[0]))===0);}
  const matched=names.map((k,i)=>({model:k,both:exact(adjacent,i),material:exact(material,i)}));
  return {all,hold,late,adjacent:adjacent.length,material:material.length,matched,
    cases:material.map(({id,axis,times,paths})=>({id,axis,times,paths}))};
}

function checkRow(r) {
  const modes=[0,1,-1].map(k=>wrap(issued=>({issued}),r.sign,r.swap,k));
  let previous=false,changed=0,peak=0,physical=0,events=0,prior=null;
  const prefix=r.prefix.prep;
  const rows=[...prefix,...r.trace];
  for(const [j,t] of rows.entries()) {
    const result=modes.map(m=>m(t.issued)),[a,b,c]=result;
    check(norm(minus(a.measured,t.measured))===0 && a.events===t.events,"Replay mismatch");
    if(j<prefix.length) check(JSON.stringify(a.steps)===JSON.stringify(t.steps),"Prefix mismatch");
    const d=minus(b.measured,a.measured);
    check(norm(add(d,minus(c.measured,a.measured)))<1e-10,"Opposed steps");
    check(Math.max(...d.map(Math.abs))<=2*step+1e-10,"Large offset");
    const shifted=norm(d)>1e-10;
    if(shifted) {
      check(!previous && prior?.trigger,"Wrong offset");
      changed++;
      peak=Math.max(peak,...d.map(Math.abs));
    }
    for(let i=0;i<a.steps.length;i++) {
      const face=s=>s.steps[i].slice(2,5);
      physical=Math.max(physical,norm(minus(face(a),face(b))),norm(minus(face(a),face(c))));
    }
    const different=t.issued.slice(1,4).some((x,i)=>x!==(prior?.issued[i+1]??0));
    const trigger=!!prior?.different && !different;
    if(!trigger) {
      for(const v of [b,c]) check(norm(minus(v.steps.at(-1),a.steps.at(-1)))<1e-10,"Final pose mismatch");
    } else events++;
    prior={trigger,different,issued:t.issued};
    previous=shifted;
  }
  return {seed:r.seed,wait:r.offer===null,events,changed,peakCounts:peak/step,peakBaseMm:1000*physical};
}

function report() {
  const checks=[];
  for(let g=0;g<4;g++) {
    const file=root+"/bank-"+g+".json.gz";
    const buf=readFileSync(file);
    check(hash(buf)===hashes[file],"Changed receipts");
    for(const r of JSON.parse(gunzipSync(buf))) checks.push(checkRow(r));
  }
  check(checks.length===44 && checks.some(r=>r.peakBaseMm>.1),"No physical change");
  return {history:history(),checks};
}
module.exports={history,checkRow};
if(require.main===module) process.stdout.write(JSON.stringify(report(),null,2)+"\n");
