"use strict";

const {requireThat,mean,minus,zeros}=require("./desk_response.cjs");
const {newMemory,delay,Execution,limitWrite,clamp,quantize,step}=require("./execution_memory.cjs");
const copy=x=>JSON.parse(JSON.stringify(x));
const avgAbs=v=>mean(v.map(Math.abs));

function random(seed) {
  return ()=>{
    seed=(Math.imul(seed,1664525)+1013904223)>>>0;
    return seed/4294967296;
  };
}

// One activation from rest, in degrees. Each read closes the loop on
// the writes issued by this instance alone. Neither plant is a real SO-101.
class Plant {
  constructor(gain,family,swapped) {
    this.family=family;
    this.permutation=swapped?[1,0,2]:[0,1,2];
    this.response=gain.map(row=>row.map(x=>x/row.at(-1)));
    this.q=zeros(3);
    this.last=zeros(3);
    this.writes=[];
    this.steps=[];
  }
  advance(sent) {
    this.steps.unshift(minus(sent,this.last));
    this.last=sent.slice();
    this.writes.unshift(this.last);
    const q=this.q.map((angle,a)=>{
      const j=this.permutation[a];
      if (this.family==="curve") {
        // CL696 knots start 25 ms after receipt. Assume 7 ms for the
        // exchange before the first write can influence an encoder.
        const row=this.response[j];
        let x=0;
        for (let k=0;k<this.steps.length;k++) {
          const p=clamp(k+1-(25+7)*.03,0,row.length),i=Math.floor(p);
          const g=i===row.length?1:(i?row[i-1]:0)*(1-p+i)+row[i]*(p-i);
          x+=g*this.steps[k][a];
        }
        return x;
      }
      requireThat(this.family==="limited","Bad family");
      const target=this.writes[[3,0,1][j]]?.[a]??0;
      const delta=target-angle;
      const active=Math.sign(delta)*Math.max(0,Math.abs(delta)-.04);
      return angle+clamp(active*[.4,.78,.52][j],-.55,.55);
    });
    this.q=q;
    return q.map(quantize);
  }
}

// Independent motions with staggered direction changes, holds and a
// common final zero request. The policy sees only one sample at a time.
function demand(seed) {
  const draw=random(seed);
  const columns=[0,1,2].map(()=>{
    const track=[];
    let q=0,sign=draw()<.5?-1:1;
    while (track.length<54) {
      const end=sign*(.35+draw()*1.35),n=5+Math.floor(draw()*6);
      for (let i=1;i<=n;i++) track.push(q+(end-q)*i/n);
      q=end;
      sign=-sign;
      if (draw()<.5) track.push(q,q);
    }
    track.length=54;
    for (let i=1;i<=6;i++) track.push(track[53]*(1-i/6));
    return track.concat(zeros(10));
  });
  return columns[0].map((_,i)=>columns.map(col=>col[i]));
}

function episode(body,seed,memory,mode) {
  const loop=new Execution(memory,mode), plant=new Plant(...body);
  let q=zeros(3),issued=zeros(3),prev=zeros(3),cost=0;
  const forward=[],reverse=[],errors=[],sign=zeros(3),window=zeros(3);
  for (const target of demand(seed)) {
    loop.observe(q);
    const sent=limitWrite(loop.request(target),issued);
    const stepChange=minus(sent,issued);
    requireThat(sent.every(v=>Math.abs(v)<=3) && stepChange.every(v=>Math.abs(v)<=8*step),"Limit");
    cost+=avgAbs(stepChange);
    loop.accept(sent);
    issued=sent;
    q=plant.advance(sent);
    errors.push(avgAbs(minus(q,target)));
    for (let j=0;j<3;j++) {
      const dir=Math.sign(target[j]-prev[j]);
      if (dir && sign[j]*dir<0) window[j]=3;
      if (dir) sign[j]=dir;
      if (window[j]>0) {
        reverse.push(Math.abs(q[j]-target[j]));forward.push((q[j]-target[j])*sign[j]);
        window[j]--;
      }
    }
    prev=target;
  }
  loop.observe(q);
  return {along:mean(forward),overshoot:mean(forward.map(v=>Number(v<0))),mae:mean(errors),reverse:mean(reverse),first:mean(errors.slice(0,8)),
    last:errors.at(-1),travel:cost};
}

const summarize=rows=>Object.fromEntries(Object.keys(rows[0]).map(k=>[k,mean(rows.map(r=>r[k]))]));
const roles=["matched","crossed","rotated","none","lead","feedback","acquire"];
function familyTest(gain,family) {
  const bodies=[false,true].map(b=>[gain,family,b]);
  const banks=bodies.map(body=>{
    const learned=newMemory(),rotated=newMemory();
    const initial=[];
    for (const seed of [70001,70002,70003]) {
      initial.push(episode(body,seed,learned,"learn"));
      episode(body,seed,rotated,"rotate");
    }
    requireThat(learned.every(m=>m.observed===210),"Incomplete acquisition");
    return {learned,rotated,initial};
  });
  const results=bodies.map((body,i)=>{
    const here=banks[i],other=banks[1-i];
    const series={};
    for (const role of roles) {
      const bank=({matched:here.learned,crossed:other.learned,rotated:here.rotated})[role];
      const mode=bank?"freeze":role==="acquire"?"learn":role;
      series[role]=zeros(8).map((_,j)=>episode(body,70011+j,bank?copy(bank):newMemory(),mode));
    }
    const control=episode(body,70011,here.learned,"freeze");
    requireThat(JSON.stringify(control)===JSON.stringify(series.matched[0]),"Memory restart failed");
    const scores=Object.fromEntries(roles.map(k=>[k,summarize(series[k])]));
    const gains=series.matched.map((row,j)=>series.crossed[j].mae-row.mae);
    const wins=gains.filter(g=>g>1e-9).length;
    const withoutBest=mean(gains.slice().sort((a,b)=>a-b).slice(0,-1));
    const passes=scores.matched.mae<=.95*scores.crossed.mae && wins>=6 && withoutBest>0
      && scores.matched.mae<scores.rotated.mae;
    return {lead:delay(here.learned),initial:here.initial,wins,withoutBest,passes,scores,series};
  });
  const scores=Object.fromEntries(roles.map(k=>[k,summarize(results.map(r=>r.scores[k]))]));
  const simple=["none","lead","feedback"].sort((a,b)=>scores[a].mae-scores[b].mae);
  const best=scores[simple[0]];
  const tracking=simple.every(k=>scores.matched.mae<scores[k].mae && scores.matched.reverse<scores[k].reverse)
    && scores.matched.last<=best.last+.09;
  return {family,retention:results.every(r=>r.passes),tracking,scores,results};
}

function selfCheck() {
  const a=newMemory(),ctrl=new Execution(a);
  ctrl.observe(zeros(3));
  ctrl.request([.4,0,0]);
  ctrl.accept([.2,0,0]);
  requireThat(a[0].observed===0,"Early label");
  ctrl.observe([.1,0,0]);
  requireThat(Math.abs(a[0].b[0]-.02)<1e-12 && a[0].observed===1,"Expected actual write");
  requireThat(delay(a)[0]>0 && delay(a)[1]===0,"Axis leak");
  const previous=zeros(3),r=limitWrite([10,-10,.001],previous);
  requireThat(r[0]===8*step && r[1]===-8*step && r[2]===0,"Write rounding");
  const fresh=new Execution(copy(a),"freeze");
  requireThat(fresh.inputs.flat().every(x=>x===0) && fresh.sent.every(x=>x===0),"Stale history");
}

function main(gain,write) {
  selfCheck();
  const results=["curve","limited"].map(f=>familyTest(gain,f));
  const keep=results.every(r=>r.retention && r.tracking);
  write(JSON.stringify({keep,results},(_,v)=>typeof v==="number"?+v.toFixed(7):v,2)+"\n");
}

module.exports={Plant,random};
if (require.main===module)
  main(require("../../artifacts/cl696_desk_response/results.json").gain,s=>process.stdout.write(s));
