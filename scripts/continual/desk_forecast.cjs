"use strict";

// CL697. Offline prediction on public tapes. No device interaction.
const {requireThat,AXES,minus,dot,zeros,mean,parse,solve,accumulate,fit,curve}=require("./desk_response.cjs");

function memory() {
  return AXES.map(()=>({A:zeros(6).map((_,i)=>zeros(6).map((_,j)=>+(i===j))),b:zeros(6)}));
}

function train(bank,z,actual,rotate=false) {
  const residual=minus(actual,z.anchored);
  bank.forEach(({A,b},a)=>accumulate(A,b,z.inputs[a],residual[(a+Number(rotate))%3]));
}

function predict(bank,z) {
  return bank.map(({A,b},a)=>z.anchored[a]+dot(solve(A,b),z.inputs[a]));
}

// Prefix includes this exchange only after its receipt. No subsequent clock or
// future write enters any predictor. Prior command deltas are relative to zero.
function features(gain,prefix,h) {
  const r=prefix.at(-1),prev=prefix.at(-2),ms=h*1000/30;
  requireThat(r.ack<r.t+ms,"Forecast horizon already elapsed");
  const now=curve(gain,prefix,r.t),end=curve(gain,prefix,r.t+ms);
  const anchored=minus(end,now),delta=prev ? minus(r.q,prev.q) : zeros(3);
  const velocity=delta.map(d=>prev ? ms*d/(r.t-prev.t) : 0);
  const inputs=AXES.map((_,a)=>[
    r.q[a]-now[a], delta[a], r.u[a]-r.q[a], r.du[a], prev?prev.du[a]:0, anchored[a]
  ]);
  return {inputs,anchored,simple:{still:zeros(3),velocity,curve:minus(end,r.q),anchored}};
}

// The callback for a matured label runs before the next forecast. Forecasts
// without a later read stay unscored and never affect memory.
function stream(tape,gain,h,onLabel,onForecast) {
  const queue=[];
  for (let i=0;i<tape.length;i++) {
    const r=tape[i];
    if (queue.length===h) {
      const point=queue.shift();
      const origin=point.origin;
      if (Math.abs(r.t-origin.t-h*1000/30)<=15) {
        const changed=tape.slice(i-h+1,i).some(v=>v.du.some(x=>x!==0));
        onLabel(point,minus(r.q,origin.q),r.t-origin.ack,changed);
      }
    }
    const z=features(gain,tape.slice(0,i+1),h);
    queue.push({origin:r,z,forecast:onForecast(z)});
  }
}

function compare(tapes,h) {
  const trainSet=tapes.slice(0,10),test=tapes.slice(10);
  const gain=fit(trainSet),frozen=memory();
  for (const tape of trainSet) {
    stream(tape,gain,h,({z},y)=>train(frozen,z,y),()=>null);
  }
  const copy=x=>JSON.parse(JSON.stringify(x));
  const carry=copy(frozen),broken=copy(frozen),cold=memory();
  const perTrial=test.map(tape=>{
    const learners={carry,broken,cold,reset:copy(frozen)};
    const scored=[];
    stream(tape,gain,h,({origin,z,forecast},y,lead,changed)=>{
      const error={};
      for (const [key,v] of Object.entries(forecast)) error[key]=minus(v,y).map(Math.abs);
      scored.push({origin:origin.t,lead,changed,error});
      for (const [name,bank] of Object.entries(learners)) train(bank,z,y,name==="broken");
    },z=>{
      const predictions={...z.simple,frozen:predict(frozen,z)};
      for (const [name,bank] of Object.entries(learners)) predictions[name]=predict(bank,z);
      return predictions;
    });
    const keys=Object.keys(scored[0].error);
    function subset(points) {
      const n=points.length;
      if (!n) return {n};
      const mae={};
      for (const k of keys) mae[k]=mean(points.map(p=>mean(p.error[k])));
      return {n,mae};
    }
    return {id:tape[0].id,skipped:tape.length-h-scored.length,
      minLead:Math.min(...scored.map(p=>p.lead)), maxLead:Math.max(...scored.map(p=>p.lead)),
      all:subset(scored),first:subset(scored.filter(p=>p.origin===0)),
      early:subset(scored.filter(p=>p.origin<=160)),late:subset(scored.filter(p=>p.origin>160)),
      changed:subset(scored.filter(p=>p.changed)),held:subset(scored.filter(p=>!p.changed)),
      axis:Object.fromEntries(keys.map(k=>[k,AXES.map((_,a)=>mean(scored.map(p=>p.error[k][a])))]))};
  });
  const keys=Object.keys(perTrial[0].all.mae);
  const summary={};
  for (const s of ["all","first","early","late","held","changed"]) {
    const trials=perTrial.map(d=>d[s]).filter(u=>u.n);
    const n=trials.reduce((x,y)=>x+y.n,0);
    const mae=n?Object.fromEntries(keys.map(k=>[k,mean(trials.map(x=>x.mae[k]))])):null;
    summary[s]={n,trials:trials.length,mae};
  }
  const overall=summary.all.mae;
  const baseline=["still","velocity","curve","anchored"].sort((a,b)=>overall[a]-overall[b])[0];
  const pairs={};
  for (const k of keys.filter(k=>k!=="carry")) {
    const gains=perTrial.map(d=>d.all.mae[k]-d.all.mae.carry);
    pairs[k]={wins:gains.filter(x=>x>1e-10).length,losses:gains.filter(x=>x< -1e-10).length,
      meanGain:mean(gains),withoutBest:mean(gains.slice().sort((a,b)=>a-b).slice(0,-1))};
  }
  const forecast=overall.carry<=.9*overall[baseline] && pairs[baseline].wins>=6;
  const continual=forecast && overall.carry<=.95*overall.frozen && pairs.frozen.wins>=6 &&
    pairs.frozen.withoutBest>0 && ["reset","cold","broken"].every(k=>overall.carry<overall[k]);
  return {h,baseline,forecast,continual,summary,pairs,perTrial};
}

function selfCheck(tape) {
  const gain=AXES.map(()=>zeros(9)),h=2;
  function simulate(rows) {
    const bank=memory(),preds=[],learned=[];
    stream(rows,gain,h,({z},y)=>{train(bank,z,y);learned.push(preds.length);},
      z=>{const p=predict(bank,z);preds.push(p);return p;});
    return {preds,learned};
  }
  const x=simulate(tape);
  requireThat(x.learned[0]===h && x.learned.length===tape.length-h,"Delayed update");
  const mutated=tape.map((r,i)=>i<5?r:{...r,u:[10,10,10],q:[-8,-8,-8],du:zeros(3)});
  const y=simulate(mutated);
  requireThat(JSON.stringify(x.preds.slice(0,5))===JSON.stringify(y.preds.slice(0,5))
    && JSON.stringify(x.preds)!==JSON.stringify(y.preds),"Prefix or learning error");
  const z=features(gain,tape.slice(0,1),h),a=memory(),b=memory();
  train(a,z,[1,2,3]); train(b,z,[1,2,3],true);
  requireThat(JSON.stringify(a.map(x=>x.A))===JSON.stringify(b.map(x=>x.A))
    && JSON.stringify(a)!==JSON.stringify(b),"Mismatched control");
}

function main(load,write) {
  const tapes=parse(load("readings.csv"));
  requireThat(tapes.length===18 && tapes.every((t,i)=>t[0].id===41+i),"Unexpected cohort");
  selfCheck(tapes[0]);
  const result={axes:AXES,primary:compare(tapes,2),longer:compare(tapes,3)};
  write(JSON.stringify(result,(_,v)=>typeof v==="number"?+v.toFixed(6):v,2)+"\n");
}

if (require.main === module) {
  const {execFileSync} = require("node:child_process");
  const root = "aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91:artifacts/real_bouncing/desk65/";
  main(name=>execFileSync("git",["show",root+name],{encoding:"utf8"}),s=>process.stdout.write(s));
}
