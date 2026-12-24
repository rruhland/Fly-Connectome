"use strict";
// CL758. Retrieve a past tool response and camera age from unlabelled motion.
const {readFileSync}=require("node:fs");
const {Surface,Forecast}=require("./face_response.cjs");
const {arr,dot,check}=require("./action_identity.cjs");

function fit(block) {
  let memory;
  for(const bout of block) {
    const filter=new Surface("pool",memory);
    for(const t of bout) filter.add(t.now,t.q,t.frames);
    memory=filter.save();
  }
  return new Surface("pool",memory).coef;
}

class Recall extends Surface {
  constructor(bank,mode="recall",prior=null) {
    super("encoder");
    this.bank=bank;
    this.mode=mode;
    this.ages=[.025,.050,.075];
    this.cost=bank.map((_,i)=>this.ages.map(()=>prior?.[i]??0));
    this.combine();
  }
  combine() {
    const min=Math.min(...this.cost.flat());
    const evidence=this.cost.map(row=>row.reduce((s,x)=>s+Math.exp(min-x),0));
    const total=evidence.reduce((s,x)=>s+x,0);
    this.prob=evidence.map(x=>x/total);
    this.coef=arr(this.bank[0].length,k=>this.bank.reduce((s,b,i)=>{
      const j=this.mode==="rotated"?(i+2)%this.bank.length:i;
      return s+b[k]*this.prob[j];
    },0));
  }
  add(now,q,frames) {
    // Freeze encoder displacement before processing each delivered mark.
    super.add(now,q,[]);
    for(const [stamp,face] of frames) {
      check(stamp>this.stamp && stamp<=now,"Invalid delivery");
      this.stamp=stamp;
      if(!face) continue;
      if(this.held.length<5) {
        this.held.push(face);
        const center=k=>this.held.map(f=>f[k]).sort((a,b)=>a-b)[2];
        if(this.held.length===5) {
          this.base=center(1);
          this.scale=76/center(2);
        }
        continue;
      }
      if(this.mode==="mean") continue;
      const y=(this.base-face[1])*this.scale;
      this.ages.forEach((age,j)=>{
        const t=(stamp-this.start-age)*30;
        const x=this.changes(t),z=this.at(t);
        this.bank.forEach((b,i)=>{
          const error=y-z-dot(b,x);
          this.cost[i][j]=.98*this.cost[i][j]+.5*Math.min(16,(error/1.5)**2);
        });
      });
      this.combine();
    }
  }
}

function simulate(bank,bout) {
  const filters=[new Surface("encoder"),new Surface("reset"),
    ...["recall","rotated","mean"].map(mode=>new Recall(bank,mode))];
  const estimator=new Forecast(filters);
  return bout.map(t=>({...estimator.read(t),prob:filters[2].prob}));
}
module.exports={fit,Recall,simulate};
if(require.main===module) {
  const {blocks,bouts}=JSON.parse(readFileSync(0,"utf8"));
  const bank=blocks.map(fit);
  process.stdout.write(JSON.stringify({bank,pred:bouts.map(b=>simulate(bank,b))}));
}
