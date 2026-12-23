"use strict";

// CL702. Offline hooks for the reduced delayed-contact simulation.
const {mean,scale,minus,add,proposal,check,prior,practice}=require("./action_identity.cjs");
const {newMemory,delay,Execution}=require("./execution_memory.cjs");
const {random}=require("./lag_probe.cjs");
const {episode,ready,dt,degrees,external,wrist,capture,localize,summarize,bodies}=require("./delayed_contacts.cjs");

class Adapter {
  constructor(history,phase) {
    this.history=history;
    this.phase=phase;
    this.offsets=[];
    this.pending=[];
    this.memory=newMemory(5);
    // Prior expectation: the encoder has yet to reflect either of the two
    // latest writes. Each new observation can revise that expectation.
    for (const m of this.memory) m.b[0]=m.b[1]=1;
    this.learner=new Execution(this.memory);
    this.advances=[];
  }
  allowed(pos,sample) {
    if (!pos || !sample?.marker) return false;
    const hand=localize(sample.marker);
    if (!hand) return false;
    const height=pos[2]-hand[2];
    if (this.offsets.length<6) {
      this.offsets.push(height);
      return false;
    }
    return height<mean(this.offsets)-.012;
  }
  wait(t,packet) {
    if (!this.history) return;
    if (!packet) this.pending=[];
    else this.pending=[...this.pending.slice(-1),[t,packet.slice()]];
  }
  before(action,q) {
    // Update only the optical fit from the retained prefix. No writes
    // issued retrospectively and no learning pairs from before activation.
    for (const [t,p] of this.pending) action(t,p);
    this.pending=[];
    this.learner.observe(scale(minus(q,ready),degrees));
    this.advance=delay(this.memory);
    if (this.phase==="swap")
      [this.advance[1],this.advance[2]]=[this.advance[2],this.advance[1]];
    if (this.phase==="fixed") this.advance.fill(2);
    if (this.phase==="none") this.advance.fill(0);
    this.advances.push(this.advance.slice(1,4));
  }
  read(mem,s,response) {
    if (!response || this.phase==="none") return proposal(mem,s,response);
    const [target,v,left]=response;
    // Each joint queries the table readout at its effective remaining time.
    // The base table player already expires its request two ticks after
    // the encounter. Shift that same expiry with the query.
    const cache=new Map();
    return this.advance.map((lag,j)=>{
      const remaining=left-2*lag;
      if (remaining<=-2) return 0;
      if (!cache.has(lag)) cache.set(lag,proposal(mem,s,[target,v,remaining]));
      return cache.get(lag)[j];
    });
  }
  receipt(next) { this.learner.accept(next); }
}

function stimulus(kind,seed) {
  const draw=random(seed+15100);
  function carry(start,setup,i) {
    const t=i*dt;
    const fall=kind==="accelerate"?4.905*t*t:({hold:0,lower:.09,carry:.65,missing:.65})[kind]*t;
    return add(start,[0,0,-Math.min(setup.offset[2]-.07,fall)]);
  }
  function mark(sample,q,i,start,current) {
    // Render one persistent landmark on the carrying hand. The learner
    // receives no indication of release or its time, only pixel pairs.
    if (kind==="missing" && i>=0) return;
    const p=add(kind==="drop"?start:current,[.027,.002,.004]);
    sample.marker={outside:capture(external,p,[draw()-.5,draw()-.5]),
      hand:capture(wrist(q),p,[draw()-.5,draw()-.5]),enc:sample.enc};
  }
  return {carry,mark};
}

function run(table,optics,gain,family,swap,seed,name,kind="drop") {
  const [context,phase]=name.split("_");
  const adapter=["speed","passive"].includes(name)?null:new Adapter(context==="retain",phase);
  const role=name==="passive"?"hold":"execution";
  const {details,outputs}=episode(table,optics,gain,family,swap,seed,role,kind,
    {adapter,...stimulus(kind,seed)});
  const first=details.contacts[0],second=details.contacts[1];
  const at=ms=>adapter?.advances[Math.floor(ms/1000/dt)-details.trigger]??null;
  const summary={seed,trigger:details.trigger,write:details.write,motion:details.motion,
    expired:details.expired,settled:details.settled,end:details.end,count:details.count,
    active:details.active,first:first??null,second:second??null,
    atFirst:first?at(first.ms):null,atSecond:second?at(second.ms):null};
  return {summary,details,outputs};
}

function selfCheck() {
  const m=new Adapter(true,"online");
  m.wait(6,[1,2,3]);
  m.wait(8,[2,3,4]);
  m.wait(10,[3,4,5]);
  const times=[];
  m.before(t=>times.push(t),ready);
  check(times.join()==="8,10" && !m.pending.length,"Bad wait history");
  check(m.advance.every(v=>v===2),"No shared initialization");
  m.receipt([0,0,.5,0,0]);
  m.before(()=>{},add(ready,[0,0,.3,0,0],1/degrees));
  check(m.advance[2]<2 && m.advance[1]===2,"Missing axis evidence");
  check(!m.allowed([0,0,0],null),"Missing hand");
}

const names=["speed","passive",...["restart","retain"].flatMap(s=>
  ["none","fixed","online","swap"].map(k=>s+"_"+k))];
function analyze(table,optics,gain) {
  selfCheck();
  const trials=[],waiting=[];
  for (const [family,swapped] of bodies) {
    for (const [j,kind] of ["hold","lower","carry","accelerate","missing"].entries()) {
      const seed=70231+5*bodies.findIndex(([f,s])=>family===f && swapped===s)+j;
      const detail={};
      for (const role of ["speed","retain_none"]) {
        const {trigger,write,motion}=run(table,optics,gain,family,swapped,seed,role,kind).summary;
        detail[role]={trigger,write,motion};
      }
      waiting.push({family,swapped,kind,seed,detail});
    }
    for (let seed=70211;seed<=70214;seed++) {
      const data={},full={},diff={},traces={};
      for (const name of names) {
        const r=run(table,optics,gain,family,swapped,seed,name);
        full[name]=r.details;
        data[name]=r.summary;
        traces[name]=r.outputs;
      }
      for (const other of ["retain_none","retain_fixed","retain_swap"]) {
        const j=traces.retain_online.findIndex((v,i)=>
          minus(v,traces[other][i]).some(d=>Math.abs(d)>1e-10));
        diff[other]=j<0?null:j-15;
        if (j<0) check(full.retain_online.count===full[other].count,"Causal mismatch");
      }
      trials.push({seed,family,swapped,data,full,diff});
    }
  }
  function score(rows,k) {
    const details=rows.map(r=>r.full[k]);
    const second=details.flatMap(d=>d.contacts.length>=2?[d.contacts[1]]:[]);
    return {...summarize(details),secondSeen:second.length,secondUp:second.filter(c=>c.speed>.01).length,
      secondActive:second.filter(c=>c.speed>.01 && c.height>=.045).length,
      secondMeanSpeed:second.length?mean(second.map(c=>c.speed)):null};
  }
  const scores=Object.fromEntries(names.map(k=>[k,score(trials,k)]));
  const family={};
  for (const f of ["curve","limited"])
    family[f]=Object.fromEntries(names.map(k=>[k,score(trials.filter(t=>t.family===f),k)]));
  const pairs={};
  for (const [a,b] of [["retain_none","restart_none"],["retain_fixed","retain_none"],
    ["retain_online","retain_none"],["retain_online","retain_fixed"],["retain_online","retain_swap"]]) {
    const gains=trials.map(t=>Number(t.full[a].count>=2)-Number(t.full[b].count>=2));
    pairs[a+"_vs_"+b]={wins:gains.filter(v=>v>0).length,lost:gains.filter(v=>v<0).length,
      withoutBest:gains.reduce((s,v)=>s+v,0)-Math.max(...gains)};
  }
  const early=scores.retain_none,late=scores.restart_none;
  const advance=k=>scores[k].two>=3 && scores[k].two-early.two>=2
    && Object.values(family).every(f=>f[k].two>=1);
  const gates={
    cue:waiting.every(r=>r.detail.retain_none.write==null) && early.triggered>=15 && !early.early,
    history:late.writeMs-early.writeMs>=1000*dt-1e-8 && early.first>=late.first,
    fixed:advance("retain_fixed"),adaptive:advance("retain_online"),
    identification:advance("retain_online") && ["retain_fixed","retain_swap"].every(k=>
      scores.retain_online.two>=scores[k].two+2 && scores.retain_online.three>=scores[k].three
      && pairs["retain_online_vs_"+k].withoutBest>0)
  };
  return {gates,scores,family,pairs,waiting,trials:trials.map(({full,...r})=>r)};
}

function main(read,write) {
  const source=prior(practice(read),read("cl651_fresh_motion/carry/live-3.json.gz"));
  check(source.n===74770 && source.strokes===22,"Donor mismatch");
  const optics=read("cl666_motion_frame/results.json").symmetric;
  const gain=read("cl696_desk_response/results.json").gain;
  const result=analyze(source.bank,optics,gain);
  write(JSON.stringify(result,(_,v)=>typeof v==="number"?+v.toFixed(6):v)+"\n");
}

module.exports={Adapter,stimulus};
if (require.main===module) {
  const {readFileSync}=require("node:fs");
  const {gunzipSync}=require("node:zlib");
  main(path=>{
    const data=readFileSync("artifacts/"+path);
    return JSON.parse((path.endsWith(".gz")?gunzipSync(data):data).toString("utf8"));
  },s=>process.stdout.write(s));
}
