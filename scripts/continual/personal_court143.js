// Local numeric input -> prior forecast -> recording update -> independent
// simulation. No files, device, communication, graphics or simulator service.
(() => {
  "use strict";
  const axes = [0,1,2], zeros = n => Array(n).fill(0);
  const dot = (x,w) => x.reduce((s,v,i) => s+v*w[i],0);
  const check = (ok) => { if (!ok) throw Error("Inconsistent timing or motion data."); };
  const finite = (v,n) => Array.isArray(v) && v.length===n && v.every(Number.isFinite);
  const median = a => {
    a = [...a].sort((x,y) => x-y);
    return (a[(a.length-1)>>1]+a[a.length>>1])*.5;
  };

  function validate(p) {
    check(p && Array.isArray(p.issued));
    const n=p.issued.length;
    check(n>0 && n<=512 && Array.isArray(p.positions) && p.positions.length===n+1);
    check(finite(p.sampled,n+1) && finite(p.acknowledged,n));
    check(p.positions[0].every(x=>x===0));
    check([...p.issued,...p.positions].every(r=>finite(r,3)&&r.every(x=>Math.abs(x)<=1024)));
    for (let i=0;i<n;i++) {
      const a=p.sampled[i], b=p.sampled[i+1], s=p.acknowledged[i];
      check(a<=s && s<=b && b>a && b-a<.090);
    }
  }

  class Arm {
    constructor(prior) {
      check(prior.length===3 && prior.every(a=>finite(a,9)));
      this.w=prior.map(row=>row.concat(row.slice(0,8)));
      this.p=axes.map(()=>Array.from({length:17},(_,i)=>zeros(17).map((_,j)=>i===j ? 1/256 : 0)));
      this.delay=.007602;
      this.count=0;
    }
    features(events,t) {
      const x=axes.map(()=>zeros(17));
      for (const [stamp,u] of events) {
        const f=Math.min(9,30*(t-stamp)), l=Math.floor(f), a=f-l;
        check(l>=0);
        for (const j of axes) {
          const d=u[j], b=d>0 ? 9 : 0;
          if (d===0) continue;
          if (l===9) x[j][8]+=d;
          else {
            if (l>0) x[j][b+l-1]+=d*(1-a);
            x[j][l===8?8:b+l]+=d*a;
          }
        }
      }
      return x;
    }
    estimate(events,t) {
      return this.features(events,t).map((x,i)=>dot(x,this.w[i]));
    }
    update(x,y) {
      for (const j of axes) {
        const v=x[j], p=this.p[j], w=this.w[j];
        if (!v.some(u=>u!==0)) continue;
        const d=p.map(r=>dot(r,v)), z=1+dot(v,d), err=y[j]-dot(v,w);
        check(Number.isFinite(z) && z>0);
        for (let i=0;i<17;i++) {
          const g=d[i]/z;
          w[i]+=g*err;
          for (let k=0;k<17;k++) p[i][k]-=g*d[k];
        }
      }
    }
    measure(path,learn) {
      // No assimilation while predicting this held-out trace.
      validate(path);
      let last=zeros(3);
      const changes=[], delays=[], predictions=[], later=[];
      for (let i=0;i<path.issued.length;i++) {
        const t=path.sampled[i], ack=path.acknowledged[i], ref=path.issued[i];
        const delta=ref.map((x,k)=>x-last[k]);
        if (delta.some(u=>u!==0)) delays.push(ack-t);
        changes.push([ack,delta]);
        predictions.push(this.estimate(changes,Math.max(t+1/30,ack)));
        if (learn) later.push(this.features(changes,path.sampled[i+1]));
        last=ref;
      }
      if (learn && delays.length) {
        later.forEach((x,i)=>this.update(x,path.positions[i+1]));
        this.delay=this.delay*.25+.75*median(delays);
        this.count++;
      }
      return predictions;
    }
    kernels() {
      const times=[...Array.from({length:10},(_,j)=>Math.max(0,(1+j)/30-this.delay)),1];
      return [-1,1,1].flatMap(s=>{
        const values=times.map(t=>this.estimate([[0,[s,s,s]]],t));
        return axes.flatMap(i=>values.map(y=>s*y[i]));
      });
    }
    snapshot() {
      const response=this.kernels();
      return {response, count:this.count, delay:this.delay, valid:response.every(x=>Number.isFinite(x)&&Math.abs(x)<=4)};
    }
  }

  function histories(prior,paths) {
    check(paths.length<=32);
    const table=new Arm(prior), cold=new Arm(prior.map(row=>row.map(()=>0)));
    const held=new Arm(prior);
    const steps=[table.snapshot()], records=[];
    for (const p of paths) {
      const predictions=[table.measure(p,true),held.measure(p,false),cold.measure(p,true)];
      const errors=predictions.map(a=>a.map((r,i)=>r.map((value,j)=>Math.abs(p.positions[i+1][j]-value))));
      const mae=errors.map(e=>e.flat().reduce((x,y)=>x+y)/(3*e.length));
      records.push({mae,errors,predictions});
      steps.push(table.snapshot());
    }
    return {steps,records};
  }

  class Court {
    constructor(raw,bytes) {
      this.data=raw;
      const module=new WebAssembly.Module(bytes);
      check(WebAssembly.Module.imports(module).length===0);
      const {memory,area143,simulate143,_initialize}=new WebAssembly.Instance(module,{}).exports;
      _initialize();
      this.play=simulate143;
      this.buffer=new Float64Array(memory.buffer,area143(),6619);
      check(finite(raw.base,106) && finite(raw.drive,48));
    }
    offer(snapshot,h,i,j,role,skill) {
      const d=this.data, x=this.buffer;
      const p=d.physical[h][i][j], lens=d.lens[i][j].flat();
      check(snapshot.valid && finite(snapshot.response,99) && finite(skill,10));
      check(finite(p,192) && finite(lens,672));
      x.set(d.base); x.set(d.drive,106); x.set(p,154);
      x.set(snapshot.response,346); x.set(lens,445); x.set(skill,1117);
      let status;
      try { status=this.play(role); }
      catch { throw Error("Outside the local model. This simulation is unavailable."); }
      if (status!==0) throw Error("The recording cannot be represented by this simulation.");
      const score=Array.from(x.slice(1127,1142));
      const eventCount=score[6];
      check(eventCount>=0 && eventCount<96);
      const events=Array.from({length:eventCount},(_,n)=>Array.from(x.slice(6134+n*5,6139+n*5)));
      return {score, events, skill:Array.from(x.slice(1117,1127)),
              offer:j, room:i, height:h, role,
              readings:x.slice(1142,3638), physical:x.slice(3638,6134),
              held:Array.from(x.slice(6614,6619))};
    }
    room(snapshot,h,i,role) {
      check([0,1].includes(h) && Number.isInteger(i) && i>=0 && i<8 && [0,1,2].includes(role));
      let prev=zeros(10);
      return Array.from({length:8},(_,j)=>{
        const r=this.offer(snapshot,h,i,j,role,prev);
        prev=r.skill;
        return r;
      });
    }
    panel(snapshot,h,role) {
      return Array.from({length:8},(_,i)=>this.room(snapshot,h,i,role)).flat();
    }
  }
  globalThis.personalCourt143=Object.freeze({Arm,histories,Court});
})();
