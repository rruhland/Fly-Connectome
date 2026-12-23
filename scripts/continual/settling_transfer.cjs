"use strict";
// CL727. File-only, forward-in-time scoring. All positions in degrees.
const {requireThat,AXES,zeros,minus,dot,mean,parse,solve,accumulate,fit,curve}=require("./desk_response.cjs");
const {Motion}=require("./motion_credit.cjs");

function fresh() {
  return AXES.map(()=>({A:zeros(8).map((_,i)=>zeros(8).map((_,j)=>i===j ? .25 : 0)),b:zeros(8)}));
}

function inputs(tape,i) {
  const p=tape[i],old=tape[i-1],older=tape[i-2],first=tape[i-3];
  return AXES.map((_,a)=>{
    // Distinguish a held position error from motion which began earlier.
    const q=r=>r?.q[a]??0;
    return [p.u[a]-p.q[a],p.du[a],old?.du[a]??0,older?.du[a]??0,first?.du[a]??0,
      q(p)-q(old),q(old)-q(older),q(older)-q(first)];
  });
}

const read=(state,x)=>state.map(({A,b},a)=>dot(solve(A,b),x[a]));
const write=(state,x,y,rotate=false)=>state.forEach(({A,b},a)=>accumulate(A,b,x[a],y[(a+Number(rotate))%3]));
const copy=x=>JSON.parse(JSON.stringify(x));

function train(tapes) {
  const bank=fresh();
  for(const tape of tapes) for(let i=1;i<tape.length;i++)
    write(bank,inputs(tape,i-1),minus(tape[i].q,tape[i-1].q));
  return bank;
}

function replay(tape,gain,frozen,memory) {
  const banks={...memory,reset:fresh()};
  const changed=AXES.map(()=>null);
  const motion=AXES.map(()=>new Motion());
  const records=[],prefix=[];
  let pending=null;
  for(let i=0;i<tape.length;i++) {
    const row=tape[i],old=tape[i-1];
    if(pending) {
      const observed=minus(row.q,old.q);
      const {x,forecast,flags}=pending;
      records.push({ms:old.t,lead:row.t-old.ack,flags,forecast,observed});
      for(const [key,bank] of Object.entries(banks))
        write(bank,x,observed,key==="rotated");
    }
    prefix.push(row);
    const flags=AXES.map((_,a)=>{
      if(row.du[a]!==0) changed[a]=row.t;
      const held=i>0 && row.du[a]===0;
      return {held,late:held && changed[a]!==null && row.t-changed[a]>=100,
              changed:row.du[a]!==0,opening:i<5};
    });
    const x=inputs(prefix,i);
    const issued=motion.map((m,a)=>{
      m.observe(row.q[a],true);
      m.accept(row.du[a]);
      return dot(m.inputs,m.weights);
    });
    const forecast={issued,still:zeros(3),previous:x.map(v=>v[5]),
      anchored:minus(curve(gain,prefix,row.t+1000/30),curve(gain,prefix,row.t)),
      frozen:read(frozen,x)};
    for(const [k,bank] of Object.entries(banks)) forecast[k]=read(bank,x);
    pending={x,forecast,flags};
  }
  return records;
}

function score(rows,kind,axis=null) {
  const keys=Object.keys(rows[0].forecast),eligible=[];
  for(const r of rows) for(let a=0;a<3;a++)
    if((axis===null || axis===a) && (kind==="all" || r.flags[a][kind])) eligible.push([r,a]);
  const moves=eligible.filter(([r,a])=>Math.abs(r.observed[a])>.1);
  const entry=k=>({
    error:eligible.length?mean(eligible.map(([r,a])=>Math.abs(r.forecast[k][a]-r.observed[a]))):null,
    correct:moves.filter(([r,a])=>r.forecast[k][a]*r.observed[a]>0).length
  });
  return {n:eligible.length,moving:moves.length,...Object.fromEntries(keys.map(k=>[k,entry(k)]))};
}

function analyze(csv) {
  const tapes=parse(csv),early=tapes.slice(0,10),later=tapes.slice(10);
  requireThat(tapes.length===18 && tapes.every((t,i)=>t[0].id===41+i),"Unexpected sequence");
  const frozen=train(early),gain=fit(early),groups=["all","held","late","changed","opening"];
  let memory={online:copy(frozen),rotated:copy(frozen),cold:fresh()};
  const trials=later.map(t=>{
    const rows=replay(t,gain,frozen,memory);
    memory=copy(memory);
    return {id:t[0].id,rows,scores:Object.fromEntries(groups.map(k=>[k,score(rows,k)]))};
  });
  const methods=Object.keys(trials[0].rows[0].forecast);
  function aggregate(k) {
    const data=trials.map(t=>t.scores[k]).filter(s=>s.n);
    const sum=f=>data.reduce((z,s)=>z+f(s),0);
    return {n:sum(s=>s.n),trials:data.length,moving:sum(s=>s.moving),
      ...Object.fromEntries(methods.map(m=>[m,{error:mean(data.map(s=>s[m].error)),correct:sum(s=>s[m].correct)}]))};
  }
  const scores=Object.fromEntries(groups.map(k=>[k,aggregate(k)]));
  const contrasts=Object.fromEntries(methods.filter(k=>k!=="online").map(k=>{
    const d=trials.map(t=>t.scores.held[k].error-t.scores.held.online.error);
    return [k,{d,gain:mean(d),wins:d.filter(v=>v>0).length,withoutBest:(mean(d)*d.length-Math.max(...d))/(d.length-1)}];
  }));
  const held=scores.held;
  const passes=held.online.error<=.90*Math.min(...["issued","still","previous","anchored"].map(k=>held[k].error))
    && ["frozen","reset"].every(k=>held.online.error<=.95*held[k].error && contrasts[k].withoutBest>0)
    && contrasts.rotated.gain>0 && scores.late.online.error<=scores.late.still.error;
  const leads=trials.flatMap(t=>t.rows.map(r=>r.lead));
  requireThat(Math.min(...leads)>0,"Future receipt");
  const example=trials.find(t=>t.id===56).rows.filter(r=>r.ms>=560 && r.flags[0].held);
  const shoulder=example.map(r=>({ms:r.ms,actual:r.observed[0],online:r.forecast.online[0],
    issued:r.forecast.issued[0],frozen:r.forecast.frozen[0]}));
  return {passes,lead_ms:[Math.min(...leads),mean(leads),Math.max(...leads)],scores,contrasts,shoulder,trials};
}

module.exports={fresh,inputs,replay,score,train,analyze};
if(require.main===module) {
  const root="aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91:artifacts/real_bouncing/desk65/readings.csv";
  const csv=require("node:child_process").execFileSync("git",["show",root],{encoding:"utf8"});
  const result=analyze(csv);
  process.stdout.write(JSON.stringify(result,(_,x)=>typeof x==="number"?+x.toFixed(7):x,2)+"\n");
}
