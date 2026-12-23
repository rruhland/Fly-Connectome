"use strict";

// CL699. Only the three public pitch channels. No device access.
const {practice,prior,project,ridge,solve,mean,scale,dot,arr,check,stride}=require("./action_identity.cjs");
const {parse}=require("./desk_response.cjs");
const unit=stride*180/Math.PI,h=6,lag=3;
const minus=(a,b)=>a.map((v,i)=>v-b[i]);
const columnMean=rows=>rows[0].map((_,i)=>mean(rows.map(row=>row[i])));
const zeros=()=>[0,0,0];
const copy=m=>m.map(r=>r.slice());

function update(model,x,y,w=1) {
  for (let i=0;i<x.length;i++) {
    for (let j=0;j<x.length;j++) model[i][j]+=w*x[i]*x[j];
    model[i][x.length]+=w*x[i]*y;
  }
}

// Features use both endpoints. q and ref were each logged relative to its
// own initial value. offset is an assumed q(0) minus ref(0) in degrees.
function example(tape,i,offset) {
  const end=i+lag,at=k=>k<0?zeros():tape[k].u;
  const speed=k=>k?scale(minus(tape[k].q,tape[k-1].q),1/(2*unit)):zeros();
  const ref=at(i-1),q=tape[i].q,finish=tape[end].q;
  const v0=speed(i),v1=speed(end),older=scale(minus(at(i-1),at(i-2)),1/unit);
  const x=arr(3,j=>[(finish[j]+offset-ref[j])/(h*unit),v1[j],
    (q[j]+offset-ref[j])/unit,v0[j],0,older[j]]);
  return {x,y:scale(minus(at(i),ref),1/unit),older};
}

function step(banks,{x,y,older}) {
  const center=columnMean(x),avg=mean(y);
  const diff=x.map(r=>minus(r,center));
  const out={};
  for (const k of ["online","frozen","reset","cold","exposure","rotated","delayed"]) {
    const c=solve(banks[k]);
    out[k]=x.map(v=>dot(c,v));
  }
  const shared=dot(solve(banks.shared),center),deviation=solve(banks.deviation);
  out.shared=arr(3,()=>shared);
  out.split=diff.map(v=>shared+dot(deviation,v));
  out.zero=zeros();
  out.previous=older;

  // Record all predictions first. One row per joint, with the same
  // features even for controls that change only the command labels.
  for (let j=0;j<3;j++) {
    for (const k of ["online","reset","cold"]) update(banks[k],x[j],y[j]);
    update(banks.exposure,x[j],0);
    update(banks.rotated,x[j],y[(j+2)%3]);
    update(banks.delayed,x[j],older[j]);
    update(banks.deviation,diff[j],y[j]-avg);
  }
  update(banks.shared,center,avg,3);
  return {target:scale(y,unit),errors:Object.fromEntries(Object.entries(out).map(
    ([k,v])=>[k,scale(minus(v,y),unit)]))};
}

function trialScores(records) {
  const names=Object.keys(records[0].errors);
  function subset(a,include=()=>true) {
    const pairs=a.flatMap(r=>r.target.flatMap((v,j)=>include(v)?[[r,j]]:[]));
    const mae={};
    if (pairs.length) for (const name of names)
      mae[name]=mean(pairs.map(([r,j])=>Math.abs(r.errors[name][j])));
    return {n:pairs.length,mae};
  }
  const first=records.slice(0,5);
  const components={};
  for (const name of names) {
    const residuals=first.map(r=>r.errors[name]);
    components[name]={
      common:mean(residuals.map(a=>Math.abs(mean(a)))),
      differential:mean(residuals.map(a=>mean(a.map(v=>Math.abs(v-mean(a))))))
    };
  }
  return {opening:subset(first),active:subset(first,x=>Math.abs(x)>.13+1e-10),
    small:subset(first,x=>Math.abs(x)<=.13+1e-10),all:subset(records),components};
}

function series(priorBank,tapes,offset=0) {
  const base=project(priorBank[h-1],h),banks={};
  for (const k of ["online","frozen","exposure","rotated","delayed","shared","deviation"])
    banks[k]=copy(base);
  banks.cold=project(scale(ridge()[h-1],1/560),h);
  const trials=[];
  for (const tape of tapes) {
    banks.reset=copy(base);
    const records=[];
    for (let j=lag;j<tape.length;j++) records.push(step(banks,example(tape,j-lag,offset)));
    trials.push({id:tape[0].id,...trialScores(records)});
  }
  const scores={},components={};
  for (const key of ["opening","active","small","all"]) {
    const a=trials.map(t=>t[key]).filter(t=>t.n),mae={};
    for (const name of Object.keys(a[0].mae)) mae[name]=mean(a.map(t=>t.mae[name]));
    scores[key]={n:a.reduce((s,t)=>s+t.n,0),attempts:a.length,mae};
  }
  for (const k of ["online","rotated","split","shared"]) {
    components[k]={};
    for (const type of ["common","differential"])
      components[k][type]=mean(trials.map(t=>t.components[k][type]));
  }
  const pairs={};
  for (const k of Object.keys(scores.opening.mae)) if (k!=="online") {
    const gain=trials.map(t=>t.opening.mae[k]-t.opening.mae.online);
    pairs[k]={wins:gain.filter(v=>v>1e-10).length,losses:gain.filter(v=>v< -1e-10).length,
      gain:mean(gain),withoutBest:mean(gain.slice().sort((a,b)=>a-b).slice(0,-1))};
  }
  // Conservation holds for sufficient statistics, not inverse readouts.
  const delta=[];
  for (let i=0;i<6;i++) for (let j=0;j<=6;j++) {
    delta.push(banks.shared[i][j]+banks.deviation[i][j]-base[i][j]-banks.online[i][j]);
    if (j<6) for (const k of ["rotated","exposure","delayed"])
      check(banks[k][i][j]===banks.online[i][j],"Inputs changed");
  }
  check(Math.max(...delta.map(Math.abs))<1e-9,"Lost common or differential mass");
  check(Math.abs(trials[0].opening.mae.online-trials[0].opening.mae.reset)<1e-10,"Reset failed");
  const first=trials[0].opening.mae;
  return {offset,scores,first,pairs,components,trials};
}

function analyze(a,b,csv) {
  const tapes=parse(csv);
  check(tapes.length===18 && tapes.every((t,i)=>t[0].id===41+i),"Bad cohort");
  const earlier=tapes.slice(0,10),later=tapes.slice(10);
  const r8=series(b,later),r7=series(b,earlier);
  const other=series(a,later),low=series(b,later,-.25),high=series(b,later,.25);
  const p=r8.pairs,leaders=r8.scores.opening.mae;
  const gates={
    control:["frozen","reset","rotated","delayed","exposure","zero","previous"].every(k=>p[k].gain>0),
    paired:p.frozen.wins>=6 && p.frozen.withoutBest>0,
    table:leaders.online<leaders.cold && r8.first.online<r8.first.cold,
    repeat:[other,r7,low,high].every(s=>s.pairs.frozen.gain>0 && s.pairs.rotated.gain>0),
    split:[r7,r8].every(s=>s.components.split.differential<=.9*s.components.online.differential
      && s.scores.opening.mae.split<=s.scores.opening.mae.online)
  };
  const compact=({offset,scores,first,pairs,components})=>({offset,opening:scores.opening,
    first,frozen:pairs.frozen,rotated:pairs.rotated,components});
  return {gates,r8,r7,cl692:compact(other),low:compact(low),high:compact(high)};
}

function main(read,csv,write) {
  const base=practice(read);
  const a=prior(base,read("cl641_follow_games/carry/live-0.json.gz"));
  const b=prior(base,read("cl651_fresh_motion/carry/live-3.json.gz"));
  check(a.strokes===28 && a.n===95475 && b.strokes===22 && b.n===74770,"Wrong table history");
  const result=analyze(a.bank,b.bank,csv);
  write(JSON.stringify(result,(_,v)=>typeof v==="number"?+v.toFixed(7):v,2)+"\n");
}

if (require.main===module) {
  const {execFileSync}=require("node:child_process");
  const {readFileSync}=require("node:fs");
  const {gunzipSync}=require("node:zlib");
  const path="aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91:artifacts/real_bouncing/desk65/readings.csv";
  const csv=execFileSync("git",["show",path],{encoding:"utf8"});
  main(k=>JSON.parse(gunzipSync(readFileSync("artifacts/"+k)).toString("utf8")),
    csv,s=>process.stdout.write(s));
}
