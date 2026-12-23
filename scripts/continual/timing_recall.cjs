"use strict";

// CL706. Persistence boundary for the synthetic delayed-contact test.
// The learner keeps timing statistics only, never setup or score.
const {check,mean,arr,practice,prior,dot,minus,scale}=require("./action_identity.cjs");
const {solve}=require("./desk_response.cjs");
const {random}=require("./lag_probe.cjs");
const {clamp,Execution}=require("./execution_memory.cjs");
const {ready,offer,episode,degrees,bodies}=require("./delayed_contacts.cjs");
const {stimulus}=require("./observe_first.cjs");
const {path}=require("./causal_impact.cjs");
const {Recover}=require("./recovery.cjs");

const models=["reset","pool","archive","uniform","exchanged","fixed","hold"];
const clone=x=>JSON.parse(JSON.stringify(x));
const experts=memory=>memory.map(({A,b})=>solve(A,b));
const sum=a=>a.reduce((s,v)=>s+v,0);
const lead=w=>clamp(sum(w),0,4);

class Recall extends Recover {
  constructor(mode,bank,gravity) {
    super(mode==="hold"?"hold":"proportional","original",gravity);
    this.mode=mode;
    if (mode==="pool" && bank.length) {
      this.memory=clone(bank[0]);
      this.learner=new Execution(this.memory);
    }
    this.library=bank.map(m=>{
      const w=experts(m);
      if (mode==="exchanged") [w[1],w[2]]=[w[2],w[1]];
      return w;
    });
    this.cost=arr(this.library.length+1,()=>0);
    this.forecast=[];
    this.early=null;
  }
  weights() {
    const best=Math.min(...this.cost);
    const p=this.cost.map(x=>this.mode==="uniform"?1:Math.exp(best-x));
    return scale(p,1/sum(p));
  }
  before(action,q) {
    if (this.learner.ready) {
      // Score each expert before allowing this observation to change
      // its responsibility or the local regression.
      const prior=[...this.library,experts(this.memory)],weight=this.weights();
      const gap=minus(this.learner.sent,scale(minus(q,ready),degrees));
      const errors=prior.map(w=>[1,2,3].map(j=>dot(this.learner.inputs[j],w[j])-gap[j]));
      const combined=arr(3,j=>dot(weight,errors.map(e=>e[j])));
      this.forecast.push(mean(combined.map(Math.abs)));
      errors.forEach((e,i)=>this.cost[i]+=dot(e,e)/(2*.25**2));
      if (this.forecast.length===6) this.early=this.weights();
    }
    super.before(action,q);
    if (this.mode==="fixed") this.advance.fill(2);
    else if (this.library.length) {
      const w=this.weights();
      this.advance=this.advance.map((x,j)=>dot(w,[...this.library.map(a=>lead(a[j])),x]));
    }
  }
  export(previous) {
    if (this.mode==="pool") return clone([this.memory]);
    if (["archive","uniform","exchanged"].includes(this.mode)) return clone([...previous,this.memory]);
    return [];
  }
}

// Generate offers outside the learner. Only the evaluator knows the
// velocity quadrant, activation index and whether this setup is familiar.
function design() {
  const draw=random(70600),used=new Set();
  function select(quadrant) {
    for (let trial=0;trial<500;trial++) {
      const seed=Math.floor(draw()*4294967296);
      const [x,y]=offer(seed).velocity;
      if (used.has(seed) || Number(x>0)+2*Number(y>0)!==quadrant) continue;
      used.add(seed);
      return seed;
    }
    throw Error("Could not balance offer signs");
  }
  return arr(8,h=>{
    const a=h%4,b=h<4?a^1:a^3;
    return [a,b,b,a].map((body,j)=>({body,seed:select((h+j)%4)}));
  });
}

function play(table,optics,gain,schedule,role) {
  let bank=[];
  return schedule.map(({body,seed})=>{
    const adapter=new Recall(role,bank,-optics[0][3]);
    check(adapter.learner.inputs.flat().every(x=>x===0),"Transient leakage");
    const {details:d}=episode(table,optics,gain,...bodies[body],seed,"execution","drop",
      {adapter,path,...stimulus("drop",seed)});
    if (adapter.early) check(Math.abs(sum(adapter.early)-1)<1e-10,"Weight sum");
    bank=adapter.export(bank);
    return {count:d.count,active:d.active,end:d.end,settled:d.settled,
      write:d.write,motion:d.motion,expired:d.expired,first:d.contacts[0]?.ms??null,
      early:adapter.early,error:adapter.forecast.length?mean(adapter.forecast.slice(0,6)):null,
      memoryCount:bank.length};
  });
}

function stats(rows) {
  const count=predicate=>rows.filter(predicate).length;
  const err=rows.flatMap(r=>r.error==null?[]:[r.error]);
  return {n:rows.length,writes:count(r=>r.write!==null),two:count(r=>r.count>=2),
    three:count(r=>r.count>=3),four:count(r=>r.count>=4),five:count(r=>r.count>=5),
    opening:mean(rows.map(r=>r.count)),peak:Math.max(...rows.map(r=>r.count)),
    off:count(r=>r.end==="off"),readyAfterOff:count(r=>r.end==="off" && r.settled),
    capped:count(r=>r.end==="cap"),error:err.length?mean(err):null};
}

function compare(rows,a,b) {
  const gains=rows.map(r=>Number(r.data[a].count>=4)-Number(r.data[b].count>=4));
  const byHistory=arr(8,i=>sum(gains.filter((_,j)=>rows[j].h===i)));
  const family=["curve","limited"].map(f=>sum(gains.filter((_,j)=>rows[j].family===f)));
  return {wins:gains.filter(v=>v>0).length,losses:gains.filter(v=>v<0).length,
    family,net:sum(gains),withoutBest:sum(gains)-Math.max(...byHistory)};
}

function analyze(table,optics,gain) {
  const histories=design(),rows=[];
  for (const [h,schedule] of histories.entries()) {
    const results=Object.fromEntries(models.map(k=>[k,play(table,optics,gain,schedule,k)]));
    for (const k of ["pool","archive","uniform","exchanged"]) {
      check(results[k][0].count===results.reset[0].count &&
        results[k][0].error===results.reset[0].error,"Initial memory mismatch");
    }
    schedule.forEach(({body,seed},stage)=>{
      const [family,swap]=bodies[body];
      const data=Object.fromEntries(models.map(k=>[k,results[k][stage]]));
      rows.push({h,stage,seed,offer:offer(seed),family,swap,data});
    });
  }
  const summary=items=>Object.fromEntries(models.map(k=>[k,stats(items.map(t=>t.data[k]))]));
  const all=summary(rows),stages=arr(4,i=>summary(rows.filter(r=>r.stage===i)));
  const repeat=rows.filter(r=>r.stage>=2),repeated=summary(repeat);
  const pairs=Object.fromEntries(["reset","pool","uniform","exchanged"].map(k=>
    [k,compare(repeat,"archive",k)]));
  const returning=rows.filter(r=>r.stage===3).map(r=>r.data.archive.early);
  // Return A is expert zero. A tie or absent prediction does not win.
  const recognition={observed:returning.filter(Boolean).length,
    wins:returning.filter(w=>w && w[0]>Math.max(...w.slice(1))).length,
    weights:returning};
  const recovery=compare(rows,"reset","hold"),timing=compare(rows,"reset","fixed");
  const gates={
    archive:pairs.reset.net>=2 && pairs.pool.net>=2 && pairs.uniform.net>0 &&
      pairs.exchanged.net>0 && stages[3].archive.four>stages[3].reset.four &&
      pairs.reset.withoutBest>0 && stages[1].archive.two>=stages[1].reset.two-1,
    recovery:recovery.net>=3 && recovery.family.every(v=>v>0),
    timing:all.reset.two>=all.fixed.two-1 && (all.reset.two>=all.fixed.two+3 || timing.net>=3)
  };
  return {gates,recognition,all,stages,repeated,pairs,recovery,timing,rows};
}

function main(read,write) {
  const source=prior(practice(read),read("cl651_fresh_motion/carry/live-3.json.gz"));
  check(source.n===74770 && source.strokes===22,"Donor mismatch");
  const optics=read("cl666_motion_frame/results.json").symmetric;
  const gain=read("cl696_desk_response/results.json").gain;
  const result=analyze(source.bank,optics,gain);
  write(JSON.stringify(result,(_,v)=>typeof v==="number"?+v.toFixed(6):v)+"\n");
}

module.exports={design,models,play,stats,Recall};
if (require.main===module) {
  const {readFileSync}=require("node:fs");
  const {gunzipSync}=require("node:zlib");
  main(path=>{
    const data=readFileSync("artifacts/"+path);
    return JSON.parse((path.endsWith(".gz")?gunzipSync(data):data).toString("utf8"));
  },s=>process.stdout.write(s));
}
