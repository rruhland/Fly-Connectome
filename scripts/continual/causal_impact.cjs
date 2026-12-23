"use strict";

// CL703. No actuation. Preserve CL701's 30 Hz samples, but resolve
// motion before and after the write and the delayed-response knot.
const {practice,prior,check,add,minus,norm,mean,scale,arr}=require("./action_identity.cjs");
const {ready,degrees,arm,pose,episode,offer,advance,bodies,summarize}=require("./delayed_contacts.cjs");
const {Adapter,stimulus}=require("./observe_first.cjs");
const {step,clamp}=require("./execution_memory.cjs");
const {random}=require("./lag_probe.cjs");

const receipt=7*.03,knot=32*.03;

// The response is piecewise linear in exchange age. At the knot
// the latest step has coefficient zero. All older steps have integral
// ages in sample units. This evaluation does not use q1 for those axes.
function atKnot(plant) {
  return arr(3,a=>{
    const row=plant.response[plant.permutation[a]];
    let value=0;
    for (let k=1;k<plant.steps.length;k++)
      value+=plant.steps[k][a]*row[Math.min(k,row.length)-1];
    return ready[1+a]+value/degrees;
  });
}

function path(plant,q0,q1) {
  const curve=plant.family==="curve",mid=curve?atKnot(plant):null;
  const scheduled=f=>{
    const progress=clamp((f-receipt)/(1-receipt),0,1);
    const q=add(q0,minus(q1,q0),progress);
    if (curve) for (let i=1;i<=3;i++) {
      q[i]=f<=knot?q0[i]+(mid[i-1]-q0[i])*(f/knot):
        mid[i-1]+(q1[i]-mid[i-1])*(f-knot)/(1-knot);
    }
    return q;
  };
  const points=[];
  const insert=(fraction,gravity)=>points.push({fraction,gravity,pose:pose(scheduled(fraction))});
  for (let i=0;i<20;i++) {
    const next=(i+1)/20;
    const boundary=[receipt,knot].find(k=>k>i/20 && k<next);
    if (boundary!=null) insert(boundary,true);
    insert(next,boundary==null);
  }
  check(norm(minus(points.at(-1).pose,pose(q1)))<1e-12,"Final pose mismatch");
  return points;
}

function fork(gain,corrected,move) {
  const motor=arm(gain,"curve",false),neg=n=>[0,-n*step,-n*step,-n*step,0];
  let q=motor(neg(1));
  const face=pose(q);
  const w={p:add(face.slice(0,3),face.slice(3),.036),v:[0,0,-1.4],contacts:[],elasticity:.8};
  for (let tick=0;tick<9;tick++) {
    const q1=motor(neg(move?9:1));
    advance(w,q,q1,tick,corrected?path(motor.plant,q,q1):null);
    q=q1;
  }
  const hit=w.contacts[0];
  return {...hit,active:hit.speed>.01 && hit.height>=.045};
}

function selfCheck(gain) {
  const legacy=[false,true].map(move=>fork(gain,false,move));
  const split=[false,true].map(move=>fork(gain,true,move));
  check(!legacy[0].active && legacy[1].active,"Expected old interpolation flip");
  check(split.every(c=>c.ms<32 && !c.active) && split[0].ms===split[1].ms &&
    norm(minus(split[0].outgoing,split[1].outgoing))<1e-12 &&
    Math.abs(split[0].speed-split[1].speed)<1e-12,"Changed an earlier impact");
  for (const [family,swap] of bodies) {
    const motor=arm(gain,family,swap);
    let q=ready;
    for (let i=0;i<24;i++) {
      const next=motor(arr(5,j=>Math.cos(i/4+j)));
      const pts=path(motor.plant,q,next);
      check(pts.filter(c=>c.gravity).length===20 && pts.length===22,"Wrong clock");
      if (family==="limited") check(pts.filter(c=>c.fraction<=receipt).every(c=>
        norm(minus(c.pose,pose(q)))<1e-12),"Motion before acknowledgement");
      if (family==="curve") {
        const mid=atKnot(motor.plant);
        // Direct basis at each substep, independent of endpoint interpolation.
        for (const fraction of [.05,.2,.75,.95,.96,.99]) for (let a=0;a<3;a++) {
          const row=motor.plant.response[motor.plant.permutation[a]];
          const value=motor.plant.steps.reduce((v,r,k)=>{
            const p=clamp(k+fraction-knot,0,9),j=Math.floor(p);
            return v+r[a]*((j?row[j-1]:0)*(1-p+j)+(j<9?row[j]*(p-j):0));
          },0);
          const interpolated=fraction<=knot?q[a+1]+(mid[a]-q[a+1])*fraction/knot:
            mid[a]+(next[a+1]-mid[a])*(fraction-knot)/(1-knot);
          check(Math.abs(interpolated-ready[a+1]-value/degrees)<1e-12,"Basis mismatch");
        }
      }
      q=next;
    }
  }
  return {legacy,split};
}

function dispersed(seed) {
  const draw=random(seed);
  let value;
  for (let i=0;i<8;i++) value=draw();
  return Math.floor(value*4294967296);
}
const passed=(d,n,speed)=>d.contacts.length>=n &&
  d.contacts.slice(0,n).every(c=>c.speed>speed && c.height>=.045);

function condition(table,optics,gain,family,swapped,seed,key) {
  const role=["frozen","cold"].includes(key)?key:"execution";
  const phase=["frozen","cold"].includes(key)?"online":key;
  const options={path,adapter:new Adapter(true,phase),...stimulus("drop",seed)};
  return episode(table,optics,gain,family,swapped,seed,role,"drop",options);
}

function group(table,optics,gain,seeds,roles) {
  const rows=[];
  for (const [family,swapped] of bodies) for (const seed of seeds) {
    const trials={},changed={};
    let reference;
    for (const key of roles) {
      const {details,outputs}=condition(table,optics,gain,family,swapped,seed,key);
      trials[key]=details;
      if (key==="online") reference=outputs;
      else {
        const i=outputs.findIndex((v,t)=>norm(minus(v,reference[t]))>1e-8);
        changed[key]=i<0?null:i-15;
        if (i<0) check(JSON.stringify(details)===JSON.stringify(trials.online),"Action identity");
      }
    }
    rows.push({seed,family,swapped,trials,changed});
  }
  function score(samples,k) {
    const d=samples.map(r=>r.trials[k]);
    const at=speed=>[1,2,3].map(n=>d.filter(u=>passed(u,n,speed)).length);
    const m=summarize(d);
    check(at(.01)[1]===m.two && at(.01)[2]===m.three,"Scoring mismatch");
    return {...m,mm20:at(.02),mm30:at(.03)};
  }
  const scores={},families={},contrasts={};
  for (const role of roles) {
    scores[role]=score(rows,role);
    families[role]=["curve","limited"].map(f=>score(rows.filter(t=>t.family===f),role).two);
    if (role==="online") continue;
    const delta=rows.map(t=>Number(t.trials.online.count>=2)-Number(t.trials[role].count>=2));
    const bySeed=seeds.map(seed=>delta.reduce((s,v,i)=>rows[i].seed===seed?s+v:s,0));
    contrasts[role]={wins:delta.filter(x=>x>0).length,losses:delta.filter(x=>x<0).length,
      withoutBest:bySeed.reduce((a,b)=>a+b,0)-Math.max(...bySeed),bySeed,
      changed:rows.filter(t=>t.changed[role]!=null).length};
  }
  function brief(d) {
    return {count:d.count,active:d.active,end:d.end,settled:d.settled,trigger:d.trigger,write:d.write,motion:d.motion,
      contacts:d.contacts.map(c=>[c.ms,c.speed,c.height,c.radius])};
  }
  return {releases:seeds.map(seed=>({seed,...offer(seed)})),scores,families,contrasts,
    rows:rows.map(({seed,family,swapped,trials,changed})=>({seed,family,swapped,changed,
      details:Object.fromEntries(roles.map(k=>[k,brief(trials[k])]))}))};
}

function analyze(table,optics,gain) {
  const test=selfCheck(gain);
  const original=group(table,optics,gain,[70211,70212,70213,70214],["online","fixed","swap"]);
  const fresh=group(table,optics,gain,arr(8,i=>dispersed(70301+i)),
    ["online","fixed","swap","none","frozen","cold"]);
  const {scores:s,families:f,contrasts:p}=fresh;
  const ahead=k=>f.online.every((n,i)=>n>f[k][i]);
  const gates={
    timing:["fixed","swap"].every(k=>s.online.two-s[k].two>=3 && s.online.mm20[1]>s[k].mm20[1]) &&
      ahead("fixed") && p.fixed.withoutBest>0 && s.online.three>=s.fixed.three,
    joint:s.online.two-s.frozen.two>=3 && s.online.three>=s.frozen.three,
    table:s.online.two-s.cold.two>=3 && ahead("cold")
  };
  return {gates,test,contactColumns:["ms","speed_m_s","height_m","radius_m"],original,fresh};
}
function main(read,write) {
  const source=prior(practice(read),read("cl651_fresh_motion/carry/live-3.json.gz"));
  check(source.n===74770 && source.strokes===22,"Donor mismatch");
  const optics=read("cl666_motion_frame/results.json").symmetric;
  const gain=read("cl696_desk_response/results.json").gain;
  const result=analyze(source.bank,optics,gain);
  write(JSON.stringify(result,(_,v)=>typeof v==="number"?+v.toFixed(6):v)+"\n");
}

module.exports={path,passed};
if (require.main===module) {
  const {readFileSync}=require("node:fs");
  const {gunzipSync}=require("node:zlib");
  main(path=>{
    const data=readFileSync("artifacts/"+path);
    return JSON.parse((path.endsWith(".gz")?gunzipSync(data):data).toString("utf8"));
  },s=>process.stdout.write(s));
}
