"use strict";

// CL696. Diagnostic only. No device I/O or motor commands.
function requireThat(ok, message) {
  if (!ok) throw new Error(message);
}

// The normalized Desk 65 extracts have no quoted fields.
function rows(csv) {
  requireThat(!csv.includes('"'), "Unexpected quoted field");
  const [head, ...data] = csv.trim().split(/\r?\n/);
  const keys = head.split(",");
  return data.map(line => {
    const values = line.split(",");
    requireThat(values.length === keys.length, "Unexpected column count");
    return Object.fromEntries(keys.map((key, j) => {
      const v = values[j];
      return [key, v === "" ? null : Number.isFinite(+v) ? +v : v];
    }));
  });
}

const AXES = ["shoulder", "elbow", "wrist"];
const zeros = n => Array(n).fill(0);
const same = (u,v) => u.every((x,i)=>x===v[i]);
const minus = (u,v) => u.map((x,i)=>x-v[i]);
const dot = (u,v) => u.reduce((s,x,i)=>s+x*v[i],0);
function mean(xs) {
  requireThat(xs.length && xs.every(Number.isFinite), "No finite average");
  return xs.reduce((a,b)=>a+b,0)/xs.length;
}

function parse(csv) {
  const trials = new Map();
  for (const r of rows(csv)) {
    const id = r.id;
    if (!trials.has(id)) trials.set(id, []);
    const tape = trials.get(id), prev = tape.at(-1);
    const times = [r.sense_ms,r.choose_ms,r.convert_ms,r.ack_ms];
    const t = r.read_ms, ack = t + times.reduce((a,b)=>a+b,0);
    const u = AXES.map(k=>r["cmd_"+k+"_deg"]);
    const q = AXES.map(k=>r["enc_"+k+"_deg"]);
    requireThat([id,t,...times,...u,...q].every(Number.isFinite)
      && times.every(x=>x>=0) && ack>t && (prev ? prev.ack<t : t===0 && same(q,zeros(3))),
      "Bad trace or overlapping transactions");
    const du = minus(u,prev ? prev.u : zeros(3));
    requireThat(r.wrote===1 || (r.wrote===0 && same(du,zeros(3))), "Unexpected write");
    tape.push({id,t,ack,u,q,du,wrote:r.wrote});
  }
  return [...trials.values()].sort((a,b)=>a[0].id-b[0].id);
}

// Solve a regularized symmetric positive definite system via Cholesky.
function solve(A,b) {
  const n = b.length, L = b.map(()=>zeros(n)), x = zeros(n);
  for (let i=0;i<n;i++) {
    for (let j=0;j<=i;j++) {
      let r = A[i][j];
      for (let k=0;k<j;k++) r -= L[i][k]*L[j][k];
      if (i===j) requireThat(r>0, "Nonpositive pivot");
      L[i][j] = i===j ? Math.sqrt(r) : r/L[j][j];
    }
    x[i] = (b[i]-dot(L[i],x))/L[i][i];
  }
  for (let i=n-1;i>=0;i--) {
    for (let k=i+1;k<n;k++) x[i] -= L[k][i]*x[k];
    x[i] /= L[i][i];
  }
  return x;
}

function accumulate(A,b,x,y) {
  for (let i=0;i<x.length;i++) {
    b[i] += x[i]*y;
    for (let j=0;j<x.length;j++) A[i][j] += x[i]*x[j];
  }
}

function basis(tape, t, axis) {
  const x=zeros(9);
  for (const r of tape) {
    const age=t-r.ack;
    if (age<=25) break;
    const p=Math.min(9,(age-25)*.03);
    const i=Math.floor(p);
    if (i>0) x[i-1] += r.du[axis]*(1-p+i);
    if (i<9) x[i] += r.du[axis]*(p-i);
  }
  return x;
}

function fit(trials) {
  return AXES.map((_,a)=>{
    const b=zeros(9), A=b.map((_,i)=>b.map((_,j)=>
      i===j ? (i===0 || i===8 ? 11 : 21) : Math.abs(i-j)===1 ? -10 : 0));
    for (const tape of trials) {
      for (const r of tape) accumulate(A,b,basis(tape,r.t,a),r.q[a]);
    }
    return solve(A,b);
  });
}

function curve(gain,tape,t) {
  return gain.map((w,a)=>dot(basis(tape,t,a),w));
}

function interpolate(tape,t,a) {
  const i=tape.findIndex(r=>r.t>=t);
  if (i<0) return tape.at(-1).q[a];
  if (!i) return tape[0].q[a];
  const l=tape[i-1], r=tape[i];
  return l.q[a]+(r.q[a]-l.q[a])*(t-l.t)/(r.t-l.t);
}

function replay(train) {
  const gain=fit(train);
  return {
    gain,
    models:{
      curve:tape=>tape.map(r=>curve(gain,tape,r.t)),
      target:tape=>tape.map((r,i)=>i ? tape[i-1].u : zeros(3)),
      elapsed:tape=>tape.map(r=>AXES.map((_,a)=>mean(train.map(s=>interpolate(s,r.t,a)))))
    }
  };
}

const WINDOWS={
  opening:t=>t>0 && t<=160, middle:t=>t>160 && t<=450,
  late:t=>t>450, overall:t=>t>0
};
function score(tape,y) {
  const q=tape.map(r=>r.q);
  const axis=AXES.map((_,a)=>{
    let low=0, reversal=Infinity;
    for (const r of tape) {
      low=Math.min(low,r.u[a]);
      if (r.u[a]-low>=.25-1e-10) { reversal=r.ack; break; }
    }
    const onset=z=>tape.find((r,i)=>i>0 && z[i-1][a]<=-.18 && z[i][a]<=-.18)?.t ?? null;
    const peak=z=>-Math.min(...z.map(v=>v[a]));
    const direction={all:[0,0],reversed:[0,0]};
    for (let i=2;i<tape.length;i++) {
      const prev=tape[i-2], dt=tape[i].t-prev.t, dq=q[i][a]-q[i-2][a];
      if (dt<50 || dt>85 || Math.abs(dq)<.2-1e-10) continue;
      const ok=Number(dq*(y[i][a]-y[i-2][a])>0);
      for (const key of prev.t>=reversal ? ["all","reversed"] : ["all"]) {
        direction[key][0]+=ok;
        direction[key][1]++;
      }
    }
    return {observedOnset:onset(q), predictedOnset:onset(y),
      reversal:Number.isFinite(reversal)?reversal:null, peakError:peak(y)-peak(q), direction};
  });
  const mae={};
  for (const [key,include] of Object.entries(WINDOWS)) {
    const err=tape.map((r,i)=>minus(y[i],q[i]).map(Math.abs)).filter((_,i)=>include(tape[i].t));
    mae[key]=AXES.map((_,a)=>mean(err.map(v=>v[a])));
  }
  return {id:tape[0].id,mae,axis};
}

function summarize(scores) {
  const degrees={},direction={};
  for (const key of Object.keys(WINDOWS)) {
    const byAxis=AXES.map((_,a)=>mean(scores.map(s=>s.mae[key][a])));
    degrees[key]={byAxis,mean:mean(byAxis)};
  }
  for (const key of ["all","reversed"]) {
    const pairs=scores.flatMap(s=>s.axis.map(x=>x.direction[key]));
    const correct=pairs.reduce((s,p)=>s+p[0],0), count=pairs.reduce((s,p)=>s+p[1],0);
    direction[key]={correct,count,rate:count?correct/count:null,
      trials:scores.filter(s=>s.axis.some(x=>x.direction[key][1])).length};
  }
  const dynamics=AXES.map((_,a)=>{
    const e=scores.map(s=>s.axis[a]);
    const both=e.filter(x=>x.observedOnset!==null && x.predictedOnset!==null);
    return {peakMAE:mean(e.map(x=>Math.abs(x.peakError))),both:both.length,
      missed:e.filter(x=>x.observedOnset!==null && x.predictedOnset===null).length,
      spurious:e.filter(x=>x.observedOnset===null && x.predictedOnset!==null).length,
      onsetMAEms:both.length?mean(both.map(x=>Math.abs(x.observedOnset-x.predictedOnset))):null};
  });
  return {degrees,direction,dynamics};
}

function matchingPairs(tapes) {
  const pairs=[];
  for (let i=0;i<tapes.length;i++) for (let j=i+1;j<tapes.length;j++) {
    const A=tapes[i], B=tapes[j], n=Math.min(A.length,B.length);
    let k=0;
    while(k<n && same(A[k].u,B[k].u)) k++;
    if (k>=2 && k+3<n && same(A[k].q,B[k].q) && A[k].wrote && B[k].wrote)
      pairs.push({A,B,k});
  }
  return pairs;
}

function contrast({A,B,k},training) {
  const gain=fit(training.filter(t=>t!==A && t!==B));
  const splice=(a,b)=>a.slice(0,k+4).map((r,i)=>i<k?r:{...r,u:b[i].u,du:b[i].du});
  function differences(a,b,model) {
    const read=(t,i)=>model ? curve(gain,t,t[i].t) : t[i].q;
    const shift=(t,h)=>minus(read(t,k+h),read(t,k));
    return [1,2,3].map(h=>minus(shift(a,h),shift(b,h)));
  }
  const observed=differences(A,B,false);
  const matched=differences(A,B,true);
  const swapped=differences(splice(A,B),splice(B,A),true);
  const abs=z=>mean(minus(z.flat(),observed.flat()).map(Math.abs));
  return {pair:[A[0].id,B[0].id],matchingCommands:k,observed,matched,swapped,
    mae:{matched:abs(matched),zero:abs(zeros(9)),swapped:abs(swapped)}};
}

function analyze(csv) {
  const tapes=parse(csv);
  requireThat(tapes.length===18 && tapes.every((t,i)=>t[0].id===i+41), "Cohort mismatch");
  const train=tapes.slice(0,10), test=tapes.slice(10);
  const {gain,models}=replay(train), details={}, summary={};
  for (const [key,run] of Object.entries(models)) {
    details[key]=test.map(tape=>score(tape,run(tape)));
    summary[key]=summarize(details[key]);
  }
  const forks=group=>matchingPairs(group).map(p=>contrast(p,train));
  const development=forks(train), evaluation=forks(test);
  const d=summary.curve.degrees, r=summary.curve.direction.reversed;
  const gates={opening:d.opening.mean<=.25,middle:d.middle.mean<=.35,
    controls:d.overall.mean<Math.min(summary.target.degrees.overall.mean,summary.elapsed.degrees.overall.mean),
    reversal:r.count>=12 && r.trials>=4 && r.rate>=.8,
    fork:evaluation.length===1 && evaluation.every(({mae:m})=>m.matched<Math.min(m.zero,m.swapped))};
  return {axes:AXES,summary,gates,development,evaluation,gain,details};
}

function selfCheck() {
  const close=(a,b)=>requireThat(Math.abs(a-b)<1e-9,"Mismatch "+a+" vs "+b);
  const x=solve([[4,2],[2,3]],[6,5]);
  close(x[0],1); close(x[1],1);
  const step=[{ack:7,du:[2,1,0]}], w=[1,2,3,4,5,6,7,8,9];
  close(dot(basis(step,6,0),w),0);
  close(dot(basis(step,32,0),w),0);
  close(dot(basis(step,32+1000/60,0),w),1);
  close(dot(basis(step,32+2000/30,0),w),4);
  close(dot(basis(step,510,0),w),18);
  close(dot(basis([...step,{ack:50,du:[-2,0,0]}],510,0),w),0);
  const trial=[0,1,2,3,4,5].map(i=>({t:i*33,ack:i*33+8,wrote:1,
    u:[-1,0,0],du:[i===0?-1:0,0,0],q:[0,0,0]}));
  const altered=trial.map((r,i)=>i===2 ? {...r,du:[2,0,0],u:[1,0,0]} : r);
  requireThat(matchingPairs([trial,altered])[0].k===2,"Fork indexing");
  requireThat(same(basis(trial,66,0),basis(altered,66,0)),"Same-read leakage");
  requireThat(!same(basis(trial,132,0),basis(altered,132,0)),"Delayed write lost");
}

function main(load,write) {
  selfCheck();
  const result=analyze(load("readings.csv"));
  write(JSON.stringify(result,(_,v)=>typeof v==="number" ? +v.toFixed(6) : v,2)+"\n");
}

module.exports={requireThat,AXES,zeros,minus,dot,mean,parse,solve,accumulate,basis,fit,curve,interpolate};
if (require.main === module) {
  const {execFileSync} = require("node:child_process");
  const root = "aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91:artifacts/real_bouncing/desk65/";
  main(name=>execFileSync("git",["show",root+name],{encoding:"utf8"}),s=>process.stdout.write(s));
}
