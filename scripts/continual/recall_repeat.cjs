"use strict";

// CL707. Reuse CL706 unchanged. Only the diagnostic oracle is allowed
// to look up a prior with the evaluator's hidden identity.
const {practice,prior,check,arr}=require("./action_identity.cjs");
const {random}=require("./lag_probe.cjs");
const {offer,episode,bodies}=require("./delayed_contacts.cjs");
const {stimulus}=require("./observe_first.cjs");
const {path}=require("./causal_impact.cjs");
const {design,models,play,stats,Recall}=require("./timing_recall.cjs");

function panel() {
  const used=new Set(design().flat().map(s=>s.seed)),draw=random(70700);
  function next(q) {
    for (let j=0;j<500;j++) {
      const seed=Math.floor(draw()*4294967296);
      const [x,y]=offer(seed).velocity;
      if (used.has(seed) || +(x>0)+2*(y>0)!==q) continue;
      used.add(seed);
      return seed;
    }
    throw Error("Cannot balance the velocity quadrants");
  }
  const deck=arr(16,h=>{
    const a=h%4,b=(h%8)<4?a^1:a^3;
    return [a,b,b,a].map((body,j)=>({body,seed:next((h+j+2*Math.floor(h/8))%4)}));
  });
  check(used.size===96,"Seed reuse");
  return deck;
}

function assisted(table,optics,gain,schedule) {
  const bank=new Map();
  return schedule.map(({seed,body})=>{
    const adapter=new Recall("pool",bank.get(body)??[],-optics[0][3]);
    const {details:d}=episode(table,optics,gain,...bodies[body],seed,"execution","drop",
      {adapter,path,...stimulus("drop",seed)});
    bank.set(body,adapter.export([]));
    const f=adapter.forecast.slice(0,6);
    return {count:d.count,active:d.active,end:d.end,settled:d.settled,
      write:d.write,motion:d.motion,expired:d.expired,first:d.contacts[0]?.ms??null,
      error:f.length?f.reduce((a,b)=>a+b)/f.length:null};
  });
}

function contrast(rows,a,b) {
  const gains=rows.map(({data:d})=>Number(d[a].count>=4)-Number(d[b].count>=4));
  const sumBy=fn=>gains.reduce((s,g,i)=>s+(fn(rows[i])?g:0),0);
  const byHistory=arr(16,h=>sumBy(r=>r.h===h));
  const family=["curve","limited"].map(f=>sumBy(r=>r.family===f));
  const net=sumBy(()=>true);
  return {wins:gains.filter(g=>g>0).length,losses:gains.filter(g=>g<0).length,
    net,withoutBest:net-Math.max(...byHistory),family,byHistory};
}

function analyze(table,optics,gain) {
  const roles=[...models,"oracle"],rows=[];
  for (const [h,schedule] of panel().entries()) {
    const data=Object.fromEntries(models.map(k=>[k,play(table,optics,gain,schedule,k)]));
    data.oracle=assisted(table,optics,gain,schedule);
    for (const k of ["archive","uniform","exchanged","pool","oracle"]) {
      check(data[k][0].count===data.reset[0].count && data[k][0].error===data.reset[0].error,"A mismatch");
    }
    check(data.oracle[1].count===data.reset[1].count && data.oracle[1].error===data.reset[1].error,"B mismatch");
    for (const [stage,{seed,body}] of schedule.entries()) {
      const [family,swap]=bodies[body];
      rows.push({h,stage,family,swap,seed,offer:offer(seed),
        data:Object.fromEntries(roles.map(k=>[k,data[k][stage]]))});
    }
  }
  const summary=items=>Object.fromEntries(roles.map(k=>[k,stats(items.map(r=>r.data[k]))]));
  const all=summary(rows),stages=arr(4,j=>summary(rows.filter(t=>t.stage===j)));
  const repeats=rows.filter(t=>t.stage>=2),repeated=summary(repeats);
  const pairs=Object.fromEntries(["reset","pool","uniform","exchanged"].map(k=>
    [k,contrast(repeats,"archive",k)]));
  const oracle=contrast(repeats,"oracle","reset");
  const early=rows.filter(r=>r.stage===3).map(r=>r.data.archive.early);
  const recognition={n:early.filter(Boolean).length,
    wins:early.filter(w=>w && w[0]>Math.max(...w.slice(1))).length};
  const recovery=contrast(rows,"reset","hold"),timing=contrast(rows,"reset","fixed");
  const gates={
    archive:pairs.reset.net>=4 && pairs.pool.net>=4 && pairs.uniform.net>0 && pairs.exchanged.net>0 &&
      stages[3].archive.four>stages[3].reset.four && pairs.reset.withoutBest>0 &&
      stages[1].archive.two>=stages[1].reset.two-2,
    timing:all.reset.two>=all.fixed.two-2 && (all.reset.two>=all.fixed.two+6 || timing.net>=6),
    recovery:recovery.net>=6 && recovery.family.every(g=>g>0)
  };
  return {gates,recognition,all,stages,repeated,pairs,oracle,recovery,timing,rows};
}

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
