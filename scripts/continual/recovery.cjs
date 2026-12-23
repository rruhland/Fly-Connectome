"use strict";

// CL705. Offline experiment. Only replace inactive joint components while
// the upstream controller has live optical evidence and authorizes movement.
const {practice,prior,check,proposal,mean,minus,norm,stride}=require("./action_identity.cjs");
const {clamp}=require("./execution_memory.cjs");
const {Adapter,stimulus}=require("./observe_first.cjs");
const {episode,ready,degrees,bodies,offer}=require("./delayed_contacts.cjs");
const {path}=require("./causal_impact.cjs");
const {Effect,seeds,scores,metrics}=require("./optical_effect.cjs");

class Recover extends Adapter {
  constructor(role,effort,gravity) {
    super(true,"online");
    this.role=role;
    this.correction=new Effect(effort,gravity);
    this.idleComponents=0;
  }
  read(mem,s,response) {
    const raw=super.read(mem,s,response);
    if (this.role==="hold") return raw;
    const h=6,cap=55/(degrees*60*stride);
    const recovery=this.role==="proportional"
      ?minus(ready,s.r).map(d=>clamp(d/(h*stride),-cap,cap))
      :proposal(mem,s,[ready,[0,0,0,0,0],h]);
    return raw.map((u,j)=>{
      if (response && response[2]-2*this.advance[j]>-2) return u;
      check(u===0,"Overwriting active proposal");
      this.idleComponents++;
      return recovery[j];
    });
  }
}

function simulate(table,optics,gain,body,seed,k) {
  const [effort,role]=k.split("_"),adapter=new Recover(role,effort,-optics[0][3]),logNormals=[];
  const {outputs,details}=episode(table,optics,gain,...body,seed,role==="frozen"?"frozen":"execution",
    "drop",{adapter,path,logNormals,...stimulus("drop",seed)});
  check(logNormals.length===details.contacts.length,"Contact mismatch");
  if (details.expired!=null) {
    const held=outputs.slice(15+details.expired);
    check(held.every(v=>norm(minus(v,held[0]))===0),"Motion requested after loss");
  }
  return {outputs,details,logNormals,idle:adapter.idleComponents};
}

function summarize(rows) {
  const y=rows.flatMap(r=>r.logNormals.length>=4?[Math.abs(r.logNormals[3][1])]:[]);
  return {...scores(rows),coverage:y.length,absY:y.length?mean(y):null,
    five:rows.filter(r=>r.details.count>=5).length,
    finalDeg:mean(rows.map(r=>r.details.rest))};
}

function analyze(table,optics,gain) {
  const deck=seeds(70500),rows=[],details=[];
  const keys=["original","double"].flatMap(e=>["hold","proportional","table","frozen"].map(r=>e+"_"+r));
  for (const pair of bodies) for (const seed of deck) {
    const data={},trial={};
    for (const k of keys) {
      const result=simulate(table,optics,gain,pair,seed,k);
      trial[k]=result;
      const {outputs,details:d,logNormals}=result;
      const baseline=trial[k.split("_")[0]+"_hold"];
      const i=outputs.findIndex((v,j)=>norm(minus(v,baseline.outputs[j]))>1e-8);
      if (i<0) check(baseline.details.count===d.count,"Unexplained score");
      data[k]={count:d.count,firstChanged:i<0?null:i-15,idle:result.idle,
        ...metrics(d),end:d.end,rest:d.rest,settled:d.settled,
        contacts:d.contacts.slice(0,5).map((c,j)=>[c.ms,c.height,c.radius,c.speed,logNormals[j][1]])};
    }
    rows.push({seed,family:pair[0],trial});
    details.push({seed,family:pair[0],swap:pair[1],data});
  }
  const scoresByRole={},pairs={};
  for (const k of keys) scoresByRole[k]=summarize(rows.map(t=>t.trial[k]));
  for (const k of keys) {
    const [effort,role]=k.split("_");
    if (role==="hold") continue;
    const orig=effort+"_hold";
    const gain=rows.map(r=>+(r.trial[k].details.count>=4)-Number(r.trial[orig].details.count>=4));
    const seedGain=deck.map(seed=>gain.reduce((s,x,i)=>rows[i].seed===seed?s+x:s,0));
    const familyGain=["curve","limited"].map(f=>gain.reduce((s,x,i)=>rows[i].family===f?s+x:s,0));
    const a=scoresByRole[k],b=scoresByRole[orig];
    const withoutBest=a.four-b.four-Math.max(...seedGain);
    const keep=a.four-b.four>=3 && familyGain.every(x=>x>0) && withoutBest>0 &&
      a.two>=b.two-2 && a.coverage>=b.coverage && a.absY<b.absY;
    pairs[k]={wins:gain.filter(x=>x>0).length,losses:gain.filter(x=>x<0).length,
      seedGain,familyGain,withoutBest,keep,
      specific:role==="table" && keep && a.four>=scoresByRole[effort+"_proportional"].four+2};
  }
  return {offers:deck.map(offer),scores:scoresByRole,pairs,
    contactColumns:["ms","height_m","radius_m","speed_m_s","normal_y"],details};
}

function main(read,write) {
  const source=prior(practice(read),read("cl651_fresh_motion/carry/live-3.json.gz"));
  check(source.n===74770 && source.strokes===22,"Donor mismatch");
  const optics=read("cl666_motion_frame/results.json").symmetric;
  const gain=read("cl696_desk_response/results.json").gain;
  const result=analyze(source.bank,optics,gain);
  write(JSON.stringify(result,(_,v)=>typeof v==="number"?+v.toFixed(6):v)+"\n");
}

module.exports={Recover};
if (require.main===module) {
  const {readFileSync}=require("node:fs");
  const {gunzipSync}=require("node:zlib");
  main(path=>{
    const data=readFileSync("artifacts/"+path);
    return JSON.parse((path.endsWith(".gz")?gunzipSync(data):data).toString("utf8"));
  },s=>process.stdout.write(s));
}
