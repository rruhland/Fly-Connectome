"use strict";

// CL704. Experiment in the reduced simulator. All effect updates are
// computed from delivered optical estimates and previous requests.
const {practice,prior,check,mean,arr}=require("./action_identity.cjs");
const {clamp}=require("./execution_memory.cjs");
const {random}=require("./lag_probe.cjs");
const {Adapter,stimulus}=require("./observe_first.cjs");
const {episode,offer,bodies,summarize}=require("./delayed_contacts.cjs");
const {path}=require("./causal_impact.cjs");

const tableEffect=-.05076930859376753;  // CL448, reciprocal.fit, axial coefficient
const roles=["original","double","fixed","adapt","center","both","fixedCenter"];

class Effect {
  constructor(role,gravity,height=.16) {
    this.role=role;
    this.gravity=gravity;
    this.height=height;
    this.center=["center","both","fixedCenter"].includes(role);
    this.adapt=["adapt","both"].includes(role);
    // One typical outcome as prior mass in relative-speed coordinates.
    this.mass=2*gravity*height;
    this.rhs=this.mass*tableEffect;
    this.previous=null;
    this.flights=0;
    this.events=[];
  }
  fit(tick,deadline,v,arrival,rest,initial) {
    const old=this.previous;
    // A later flight has a later predicted arrival after the preceding
    // deadline. Never learn from an isolated static sample or from reward.
    if (old && tick>old.deadline && deadline>old.deadline+5) {
      const out=-v[2],frame=(old.incoming+out)/2,x=old.incoming-frame;
      if (old.incoming<0 && out>0) {
        if (this.adapt) {
          this.mass+=x*x;
          this.rhs+=x*(old.request-frame);
        }
        this.flights++;
        this.events.push({tick,previous:old.incoming,estimated:out,request:old.request,
          coefficient:this.rhs/this.mass});
      }
    }
    let effort=initial;
    if (this.flights && this.role==="double") effort=initial*2;
    if (this.flights && (this.adapt || ["fixed","fixedCenter"].includes(this.role))) {
      // Public goal to speed using the table optical acceleration estimate.
      const desired=Math.sqrt(2*this.gravity*this.height),frame=(v[2]+desired)/2;
      effort=clamp(frame+(this.rhs/this.mass)*(v[2]-frame),-.3,.3);
    }
    const input=v.slice();
    if (this.center) {
      const duration=2*Math.sqrt(2*this.height/this.gravity);
      for (let a=0;a<2;a++) input[a]+=(arrival[a]-rest[a])/duration;
    }
    this.previous={deadline,incoming:v[2],request:effort};
    return {input,effort};
  }
}

function seeds(base=70400) {
  const draw=random(base);
  return arr(8,()=>{
    let seed;
    for (let j=0;j<17;j++) seed=Math.floor(draw()*4294967296);
    return seed;
  });
}

function simulate(table,optics,gain,family,swapped,seed,key) {
  const adapter=new Adapter(true,"online"),logNormals=[];
  adapter.correction=new Effect(key,-optics[0][3]);
  const {outputs,details}=episode(table,optics,gain,family,swapped,seed,"execution","drop",
    {adapter,logNormals,path,...stimulus("drop",seed)});
  check(logNormals.length===details.contacts.length,"Normal count");
  return {details,outputs,logNormals,events:adapter.correction.events};
}

function metrics(details) {
  const rows=details.contacts.slice(1,4);
  const height=mean(arr(3,i=>Math.abs(.16-(rows[i]?.height??0))));
  const radius=mean(arr(3,i=>rows[i]?.radius??.076));
  return {height,radius};
}

function scores(samples) {
  const d=samples.map(r=>r.details);
  const summary=summarize(d);
  const byContact=arr(4,i=>{
    const withHit=samples.filter(r=>r.details.contacts.length>i);
    if (!withHit.length) return {n:0};
    const avg=k=>mean(withHit.map(r=>r.details.contacts[i][k]));
    return {n:withHit.length,height:avg("height"),radius:avg("radius"),speed:avg("speed"),
      normalY:mean(withHit.map(r=>r.logNormals[i][1]))};
  });
  return {...summary,four:d.filter(r=>r.count>=4).length,opening:mean(d.map(r=>r.count)),
    height:mean(d.map(r=>metrics(r).height)),radius:mean(d.map(r=>metrics(r).radius)),byContact};
}

function compare(rows,keys) {
  const scoresByRole=Object.fromEntries(keys.map(k=>[k,scores(rows.map(r=>r.trials[k]))]));
  const details=rows.map(({seed,family,swapped,trials})=>{
    const data={};
    for (const k of keys) {
      const r=trials[k],d=r.details;
      const firstDiff=r.outputs.findIndex((p,t)=>p.some((v,j)=>
        Math.abs(v-trials.original.outputs[t][j])>1e-8));
      if (firstDiff<0) check(d.count===trials.original.details.count,"Changed result on unchanged action");
      data[k]={count:d.count,end:d.end,firstChanged:firstDiff<0?null:firstDiff-15,
        ...metrics(d),updates:r.events.length,firstUpdate:r.events[0]??null,
        contacts:d.contacts.slice(0,5).map((c,i)=>[c.ms,c.height,c.radius,c.speed,r.logNormals[i][1]])};
    }
    return {seed,family,swapped,data};
  });
  return {scores:scoresByRole,details};
}

function selfCheck() {
  const c=new Effect("adapt",10),zero=[0,0,0];
  const run=(t,d,v)=>c.fit(t,d,[0,0,-v],zero,zero,.1);
  check(run(1,7,2).effort===.1 && run(5,7,2).effort===.1,"First flight changed");
  const out=run(12,23,1.4);
  check(c.events.length===1 && c.events[0].coefficient<tableEffect && out.effort>.1,
    "Missing loss signal");
  run(14,23,1.4);
  check(c.events.length===1,"Repeat label");
  const r=new Effect("fixedCenter",10);
  check(r.fit(1,7,[0,0,-2],[.01,-.01,0],zero,.1).input[0]>0,"Wrong restoring cue");
}

function analyze(table,optics,gain) {
  selfCheck();
  const panel=seeds(),rows=[];
  for (const [family,swapped] of bodies) for (const seed of panel) {
    const trials={};
    for (const key of roles) trials[key]=simulate(table,optics,gain,family,swapped,seed,key);
    rows.push({seed,family,swapped,trials});
  }
  const {scores:s,details}=compare(rows,roles);
  const perFamily=["curve","limited"].map(family=>Object.fromEntries(roles.map(k=>
    [k,scores(rows.filter(t=>t.family===family).map(t=>t.trials[k])).height])));
  const delta=panel.map(seed=>mean(details.filter(t=>t.seed===seed)
    .map(t=>t.data.original.height-t.data.adapt.height)));
  const withoutBest=mean(delta.slice().sort((a,b)=>a-b).slice(0,-1));
  const centering=(a,b)=>a.radius<=.85*b.radius && a.three>=b.three-2;
  const gates={
    effort:s.adapt.height<=.85*s.original.height && s.adapt.height<Math.min(s.fixed.height,s.double.height)
      && perFamily.every(x=>x.adapt<x.original) && withoutBest>0 && s.adapt.two>=s.original.two-2,
    center:centering(s.center,s.original),coupledCenter:centering(s.both,s.adapt),
    fixedCenter:centering(s.fixedCenter,s.fixed),
    combine:s.both.four>=3+Math.max(s.original.four,s.adapt.four,s.center.four)
  };
  return {gates,scores:s,perFamily,withoutBest,delta,offers:panel.map(offer),
    contactColumns:["ms","height_m","radius_m","speed_m_s","normal_y"],details};
}

module.exports={Effect,seeds,metrics,scores,compare};
function main(read,write) {
  const source=prior(practice(read),read("cl651_fresh_motion/carry/live-3.json.gz"));
  check(source.n===74770 && source.strokes===22,"Donor mismatch");
  const optics=read("cl666_motion_frame/results.json").symmetric;
  const gain=read("cl696_desk_response/results.json").gain;
  const result=analyze(source.bank,optics,gain);
  write(JSON.stringify(result,(_,v)=>typeof v==="number"?+v.toFixed(6):v)+"\n");
}

if (require.main===module) {
  const {readFileSync}=require("node:fs");
  const {gunzipSync}=require("node:zlib");
  main(path=>{
    const data=readFileSync("artifacts/"+path);
    return JSON.parse((path.endsWith(".gz")?gunzipSync(data):data).toString("utf8"));
  },s=>process.stdout.write(s));
}
