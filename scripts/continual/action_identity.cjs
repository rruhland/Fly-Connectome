"use strict";

// CL698. Independent file-only implementation for the two archived studies.
// No device or simulator calls. Inputs are public table and drop histories.
function check(value,why) { if (!value) throw Error(why); }
const arr=(n,f)=>Array.from({length:n},(_,i)=>f(i));
const zeros=n=>Array(n).fill(0);
const sum=x=>x.reduce((a,b)=>a+b,0);
const mean=x=>{check(x.length && x.every(Number.isFinite),"Empty or invalid mean");return sum(x)/x.length;};
const dot=(a,b)=>a.reduce((r,v,i)=>r+v*b[i],0);
const norm=a=>Math.hypot(...a);
const add=(a,b,s=1)=>a.map((v,i)=>v+s*b[i]);
const scale=(a,s)=>a.map(v=>v*s);
const bound=(v,a,b)=>Math.min(b,Math.max(a,v));
const z5=zeros(5),stride=5.2/60,unit=2*Math.PI/4096,limit=55*Math.PI/(180*60*stride);
const lo=[-1.9198621771937616,-1.7453292519943224,-1.69,-1.6580628494556928,-2.7438472969992493];
const hi=[1.9198621771937634,1.7453292519943366,1.69,1.6580627293335335,2.841206309382605];
const goal=(r,u)=>r.map((a,i)=>bound(a+stride*u[i],lo[i],hi[i]));
const H=45;

// Each row stores the Gram matrix with the RHS appended as its last column.
function solve(mat) {
  const n=mat.length,m=mat.map(r=>r.slice());
  for (let i=0;i<n;i++) {
    const row=m[i],pivot=row[i];
    check(pivot>0,"Nonpositive pivot");
    for (let j=i;j<=n;j++) row[j]/=pivot;
    for (let j=0;j<n;j++) if (j!==i) {
      const w=m[j][i];
      for (let k=i;k<=n;k++) m[j][k]-=w*row[k];
    }
  }
  return m.map(r=>r[n]);
}

function ridge() {
  const reg=[2,8,8,8,16,16,32,32];
  return arr(H,()=>arr(72,i=>(i%9===Math.floor(i/9)||i===8)?reg[Math.floor(i/9)]:0));
}

// P converts the two endpoint features for target and tracking error into
// measured displacement. Remove the final action, which is unknown at query.
function project(g,h) {
  const ix=[0,2,4,5,6,7,8];
  return arr(6,i=>ix.map((c,j)=>{
    const r=ix[i];
    let x=g[9*r+c];
    if (!i) x+=g[9+c]/h;
    if (!j) x+=g[9*r+1]/h;
    if (!i && !j) x+=g[10]/h/h;
    return x;
  }));
}
const full=g=>solve(arr(8,r=>g.slice(r*9,(r+1)*9)));
const projected=(bank,h)=>solve(project(bank[h-1],h));

function state(prev,q,r) {
  return {q,r,d:scale(add(q,r,-1),1/stride),v:prev?scale(add(q,prev.q,-1),1/stride):z5,
    last:prev?.u??z5,older:prev?.last??z5};
}

function observe(memory,recent,now,variant="actual") {
  const n=Math.min(recent.length,H),x=Array(8);
  for (let h=1;h<=n;h++) {
    const past=recent[recent.length-h],g=memory[h-1];
    for (let j=0;j<5;j++) {
      x[0]=(now.r[j]-past.r[j])/(h*stride);
      x[1]=now.d[j]; x[2]=now.v[j]; x[3]=now.last[j];
      x[4]=past.d[j]; x[5]=past.v[j]; x[6]=past.last[j]; x[7]=past.older[j];
      const y=variant==="zero"?0:past.u[(j+(variant==="rotate"?4:0))%5];
      for (let i=0;i<8;i++) {
        for (let k=0;k<8;k++) g[9*i+k]+=x[i]*x[k];
        g[9*i+8]+=x[i]*y;
      }
    }
  }
  return n*5;
}

function practice(read) {
  const mem=ridge();
  let count=0;
  for (let k=0;k<4;k++) {
    for (const row of read("cl636_action_sense/case-"+k+".json.gz").rows) {
      for (let i=0;i<row.steps.length;i++) {
        const recent=[];
        let r=row.ref;
        for (let t=0;t<row.steps[i];t++) {
          const s=state(recent.at(-1),row.q[i][t],r);
          observe(mem,recent,s);
          s.u=row.u[i][t];
          r=goal(r,s.u);
          recent.push(s);
        }
        count++;
      }
    }
  }
  check(count===560,"Practice size");
  return mem.map(g=>scale(g,1/count));
}

function prior(base,data) {
  const learned=arr(H,()=>zeros(72));
  let n=0,strokes=0;
  check(data.games.length>=8,"Need eight games");
  for (const game of data.games.slice(0,8)) {
    const exchanges=game.points.flatMap(p=>p.obs.map((o,i)=>[o,p.actions[i].slice(0,5)]));
    for (const req of game.requests) {
      check(req.history===n,"Prior count");
      const recent=[];
      for (const [[,x,q,r],u] of exchanges.slice(req.tick,req.tick+H+1)) {
        if (x && x[4]>.85) break;
        const s=state(recent.at(-1),q,r);
        n+=observe(learned,recent,s);
        s.u=u;
        recent.push(s);
      }
      strokes++;
    }
    check(game.complete && game.history===n,"Game count");
  }
  const bank=base.map((g,i)=>add(g,learned[i],1/strokes));
  return {bank,n,strokes};
}

// tt1065_rotary_transfer.Arm evaluated with the CL448 table snapshot.
// The coefficient matrix contains point and normal columns, row-major.
function body(q,deg=0,poseOnly=false) {
  const coef=[0.0008401669894570237,0,-1.3056955069753984,0,0.8821349685708317,0,
    -0.000554079322421881,0,0.03173825451787446,0,0.03041567830563293,0,
    0.11334558349107197,0,0.13506672170056297,0,0.004790601387238517,0,
    0.23798157708761197,0,0.0014320736871123506,0,-0.0021658837034126267,
    -0.6718241746070164,-0.006287642849909767,0.7407106576886828];
  function pose([p,s,e,w,r]) {
    p=-p;
    r+=deg*Math.PI/180;
    const c=Math.cos,h=Math.sin,k=[0,0,1],l=[c(p),h(p),0],v=[-h(p),c(p),0];
    const basis=[[1,0,0],[0,1,0],k,l,v];
    let up;
    for (const a of [-s,-s-e,-s-e-w]) {
      up=v.map((x,i)=>-h(a)*x+c(a)*k[i]);
      basis.push(v.map((x,i)=>c(a)*x+h(a)*k[i]),up);
    }
    basis.push(l.map((x,i)=>x*c(r)+up[i]*h(r)),l.map((x,i)=>-x*h(r)+up[i]*c(r)));
    return arr(6,i=>basis.reduce((a,u,j)=>a+u[i%3]*coef[2*j+Math.floor(i/3)],0));
  }
  if (poseOnly) return pose(q);
  const tangent=arr(6,j=>q.map((_,i)=>{
    const at=d=>pose(q.map((x,k)=>k===i?x+d:x))[j];
    return (at(.0001)-at(-.0001))/.0002;
  }));
  return {pose:pose(q),tangent};
}

// Reconstruct the history-dependent optical fit from delivered packets.
function flight(plane,optics) {
  let recent=[],previous=-99,precision=.25,rhs=0;
  return (tick,x)=>{
    if (!x) return;
    if (x[6]) {previous=-99; return;}
    if (tick-previous!==2) recent=[];
    else if (recent.length===1) recent[0][5]=x[5];
    if (recent.length && x[5]-recent.at(-1)[5]>.65) recent=[];
    previous=tick;
    recent=recent.slice(-5);
    recent.push(x.slice());
    if (recent.length<3) return;
    const n=recent.length,pts=arr(3,k=>recent.map(a=>a[k]));
    const t=arr(n,i=>(i-(n-1)/2)/30),avg=dot(t,t)/(2*n),a=t.at(-1);
    let v=pts.map(col=>dot(col,t)/dot(t,t));
    const k=Math.min(norm(v)*4,optics.length-1),j=Math.min(Math.floor(k),optics.length-2);
    const row=add(optics[j],add(optics[j+1],optics[j],-1),k-j),acc=add(row.slice(1),v,row[0]);
    const time=arr(n,i=>i/30),T=arr(n-1,i=>i-(n-2)/2);
    let w=[...T.map(x=>-1/(n-1)-x*(n/2)/dot(T,T)),1];
    w=scale(w,1/dot(w,time.map(s=>.5*s*s)));
    const noise=.002**2*dot(w,w),delta=dot(w,pts[2])-acc[2],error=delta-rhs/precision;
    const strength=1/(noise*(1+error**2/(9*(noise+1/precision))));
    precision+=strength;
    rhs+=strength*delta;
    acc[2]+=rhs/precision;
    const pos=add(add(pts.map(c=>sum(c)/n),v,a),acc,.5*a*a-avg);
    v=add(v,acc,a);
    const gap=pos[2]-plane,g=acc[2],disc=v[2]**2-2*g*gap;
    if (disc<=0) return;
    const end=Math.sqrt(disc),dt=v[2]<0?2*gap/(end-v[2]):g<0?(-end-v[2])/g:-1;
    if (dt<=0 || dt>14/30) return;
    return [tick-2+60*dt,add(v,acc,dt),add(add(pos,v,dt),acc,.5*dt*dt)];
  };
}

function drive(rest,survey,optics,correction=null) {
  // Archived CL166 success fits from gravity_axis and table_reflex,
  // followed by the two CL549 impulse coefficients for roll bias.
  const effect=[-0.052296059954611056,-0.5011272646126272];
  const biasScale=0.8900314885323809+0.9017398358011172;
  const {pose,tangent:J}=body(rest),axis=pose.slice(3),pos=J.slice(0,3),rot=J.slice(3);
  const col=(M,j)=>M.map(a=>a[j]),s=arr(5,j=>dot(axis,col(pos,j)));
  const axial=scale(s,1/(dot(s,s)+.000001));
  let cross=arr(5,j=>{
    const z=col(rot,j);
    return scale(z,1/(dot(z,z)+.05));
  });
  const turnScale=arr(3,j=>Math.max(1,norm(rot.map(r=>dot(r,col(cross,j))))));
  cross=cross.map(r=>r.map((x,i)=>x/turnScale[i]));
  const delta=d=>add(body(survey.q,d).pose.slice(3),body(survey.q).pose.slice(3),-1);
  let bias=delta(1);
  bias=scale(bias,1/norm(bias));
  bias=scale(bias,dot(bias,delta(survey.visible[0])));
  const observe=flight(pose[2]+.026,optics);
  let deadline,first,turn,effort;
  return (tick,x)=>{
    const packet=observe(tick,x);
    if (packet) {
      let v;
      [deadline,v]=packet;
      if (first==null) first=v[2];
      effort=effect[0]*first;
      const cue=correction?correction.fit(tick,deadline,v,packet[2],pose.slice(0,3),effort):null;
      const input=cue?cue.input:v;
      if (cue) effort=cue.effort;
      let lateral=add(add(input,axis,-dot(input,axis)),bias,biasScale*Math.max(.25,-dot(v,axis)));
      lateral=add(lateral,axis,-dot(lateral,axis));
      turn=cross.map(r=>effect[1]*dot(r,lateral)/Math.max(.25,norm(v)));
    }
    if (deadline!=null && tick<deadline+2)
      return [add(rest,turn),scale(axial,effort/60),deadline-tick];
  };
}

const encoder=q=>q.map(v=>unit*Math.round(v/unit));

function proposal(mem,s,response) {
  if (!response) return z5;
  const [target,vel,left]=response,h=bound(left,2,H),floor=Math.floor(h);
  let c=projected(mem,floor);
  if (h>floor) c=add(c,add(projected(mem,floor+1),c,-1),h-floor);
  const aim=add(target,vel,h-left);
  const X=[scale(add(aim,s.r,-1),1/(stride*h)),scale(vel,1/stride),s.d,s.v,s.last,s.older];
  return arr(5,k=>bound(dot(c,X.map(a=>a[k])),-limit,limit));
}

function send(r,sent) {
  return r.map((v,k)=>unit*bound(Math.round(v/unit),
    Math.ceil(Math.max(lo[k],sent[k]-8*unit)/unit-1e-10),
    Math.floor(Math.min(hi[k],sent[k]+8*unit)/unit+1e-10)));
}

// The public delivery at t runs two internal updates, then one quantized
// write. Internal t-1 is processed at t, after the packet becomes available.
function replay(table,optics,record,survey,role,variant="actual") {
  const mem=role==="cold"?ridge().map(g=>scale(g,1/560)):table.map(g=>g.slice());
  const history=record.history,recent=[],outputs=[];
  let sent=history[0][1],q=encoder(sent),r=q;
  const action=drive(q,survey,optics),ns=t=>Math.round(t*1e9/60);
  let n=0,stop=null,until=150000000;
  for (let t=0;t<history.length;t++) {
    const x=history[t][0];
    if (x!=null) {
      check(t>=4 && !(t%2),"Unexpected packet clock");
      const stamp=ns(t-4);
      if (stamp+60000000>=until && stop==null) stop=t;
      until=stamp+100000000;
    }
    if (ns(t)>=until && stop==null) stop=t;
    let issued=z5;
    if (!(t%2) && stop==null) {
      for (let j=t?t-1:0;j<=t;j++) {
        if (!(j%2)) q=encoder(history[t?t-1:0][1]);
        const s=state(recent.at(-1),q,r);
        if (role!=="frozen") n+=observe(mem,recent,s,variant);
        s.u=proposal(mem,s,action(j,j%2?x:null));
        r=goal(r,s.u);
        if (!(j%2)) {
          const dest=send(r,sent);
          issued=scale(add(dest,sent,-1),1/stride);
          sent=dest;
        }
        s.issued=issued;
        s.gap=add(r,sent,-1);
        recent.push(s);
      }
    }
    outputs.push(issued);
  }
  const rms=Math.sqrt(mean(mem.map((g,k)=>norm(add(full(g),full(table[k]),-1))**2))/8);
  return {n,rms,outputs,recent,mem,stop};
}

function verify(run,record,stats) {
  check(run.outputs.length===record.tape.actions.length && run.outputs.length===stats.ticks,"Length");
  const maxError=Math.max(...run.outputs.map((u,t)=>norm(add(u,record.tape.actions[t],-1))));
  const rmsDifference=Math.abs(run.rms-stats.coefficient_rms);
  check(maxError<=1e-8 && rmsDifference<=1e-8 && run.n===stats.writes && run.stop===stats.stop,
    "Reconstruction failed "+JSON.stringify({maxError,rmsDifference,n:run.n,stop:run.stop}));
  return {ticks:run.outputs.length,maxError,rmsDifference,updates:run.n,stop:run.stop};
}

function firstDifference(a,b) {
  const i=a.findIndex((u,t)=>t<b.length && norm(add(u,b[t],-1))>1e-8);
  return i===-1?null:i;
}

const deg=180/Math.PI,pitch=[1,2,3];
const targets=["proposal","issued"];
const controls=["online","frozen","exposure","rotated","delayed","issuedFit","confidence"];

function mismatch(recent,parity) {
  const frames=recent.filter((_,j)=>j%2===parity);
  const amplitude=v=>mean(pitch.map(j=>Math.abs(v[j])));
  return {
    frames:frames.length,
    pitchProposed:frames.filter(s=>amplitude(s.u)>1e-10).length,
    pitchChangedOnWire:frames.filter(s=>amplitude(s.issued)>1e-10).length,
    proposalMAEdeg:mean(frames.map(s=>amplitude(add(s.u,s.issued,-1))))*stride*deg,
    referenceMAEdeg:mean(frames.map(s=>amplitude(s.gap)))*deg
  };
}

function auditInverse(table,run) {
  const h=6,base=project(table[h-1],h),initial=solve(base);
  const models=Object.fromEntries(controls.map(k=>[k,base.map(r=>r.slice())]));
  const tape=run.recent,errors=[];
  // Exploratory sensitivity to the mass of exact zero labels. Separate
  // axis observations by the command actually issued on the start cycle.
  const strata={changed:[],still:[]};
  let confidenceGap=0;
  for (let i=h;i<tape.length;i++) {
    const now=tape[i],past=tape[i-h];
    // Read all predictions before updating any joint at this endpoint.
    const coef=Object.fromEntries(controls.map(k=>[k,solve(models[k])]));
    confidenceGap=Math.max(confidenceGap,norm(add(coef.confidence,initial,-1)));
    const row={proposal:{},issued:{}};
    for (const target of targets) for (const k of controls) row[target][k]=0;
    for (let j=0;j<5;j++) {
      const x=[(now.q[j]-past.r[j])/(stride*h),now.v[j],past.d[j],past.v[j],past.last[j],past.older[j]];
      const y={
        online:past.u[j],exposure:0,rotated:past.u[(j+4)%5],
        delayed:i>=h+2?tape[i-h-2].u[j]:0,issuedFit:past.issued[j],confidence:dot(x,initial)
      };
      const byAxis={};
      for (const k of controls) {
        if (!(i%2) && pitch.includes(j)) {
          const pred=dot(x,coef[k]);
          row.proposal[k]+=Math.abs(pred-past.u[j])*stride*deg/3;
          byAxis[k]=Math.abs(pred-past.issued[j])*stride*deg;
          row.issued[k]+=byAxis[k]/3;
        }
        if (k==="frozen") continue;
        const m=models[k];
        for (let a=0;a<6;a++) {
          for (let b=0;b<6;b++) m[a][b]+=x[a]*x[b];
          m[a][6]+=x[a]*y[k];
        }
      }
      if (!(i%2) && pitch.includes(j))
        strata[Math.abs(past.issued[j])>1e-10?"changed":"still"].push(byAxis);
    }
    if (!(i%2)) errors.push(row);
  }
  // Independent accumulation in projected space must agree with replaying
  // the eight-dimensional motor and projecting only at readout.
  const projectionGap=norm(add(solve(models.online),projected(run.mem,h),-1));
  check(projectionGap<1e-8 && confidenceGap<1e-8,"Projection or confidence invariant failed");
  function stats(rows) {
    return Object.fromEntries(targets.map(target=>[target,Object.fromEntries(controls.map(k=>
      [k,mean(rows.map(r=>r[target][k]))]))]));
  }
  const exploratory=Object.fromEntries(Object.entries(strata).map(([key,a])=>
    [key,{n:a.length,mae:means(a,x=>x)}]));
  return {endpoints:errors.length,projectionGap,confidenceGap,exploratory,
    even:mismatch(tape,0),odd:mismatch(tape,1),firstFive:stats(errors.slice(0,5)),all:stats(errors)};
}

function means(rows,fn) {
  return Object.fromEntries(Object.keys(fn(rows[0])).map(k=>[k,mean(rows.map(r=>fn(r)[k]))]));
}

function summarize(rows) {
  const summary={};
  for (const window of ["firstFive","all"]) {
    summary[window]={};
    for (const name of targets)
      summary[window][name]=means(rows,r=>r.inverse[window][name]);
  }
  const parity={};
  for (const k of ["even","odd"]) {
    const a=rows.map(r=>r.inverse[k]);
    parity[k]={
      frames:sum(a.map(v=>v.frames)),
      pitchProposed:sum(a.map(v=>v.pitchProposed)),
      pitchChangedOnWire:sum(a.map(v=>v.pitchChangedOnWire)),
      proposalMAEdeg:mean(a.map(v=>v.proposalMAEdeg)),
      referenceMAEdeg:mean(a.map(v=>v.referenceMAEdeg))
    };
  }
  const exploratory={};
  for (const k of ["changed","still"]) exploratory[k]={
    n:sum(rows.map(r=>r.inverse.exploratory[k].n)),
    mae:means(rows,r=>r.inverse.exploratory[k].mae)
  };
  return {...summary,parity,exploratory,endpoints:sum(rows.map(r=>r.inverse.endpoints))};
}

function analyze(read) {
  const base=practice(read),optics=read("cl666_motion_frame/results.json").symmetric;
  const panels=[];
  for (const [group,file] of [
    ["cl692_second_encounter","cl641_follow_games/carry/live-0.json.gz"],
    ["cl694_encounter_repeat","cl651_fresh_motion/carry/live-3.json.gz"]
  ]) {
    const {bank,n,strokes}=prior(base,read(file));
    const rows=[],grades=read(group+"/results.json").rows;
    for (let i=0;i<4;i++) {
      const runs={},verified={};
      let sample;
      for (const role of ["reset","frozen","cold"]) {
        const data=read(group+"/"+role+"-"+i+".json.gz");
        if (role==="reset") sample=data;
        const run=replay(bank,optics,data.record,data.survey,role);
        verified[role]=verify(run,data.record,grades[i][role]);
        runs[role]=run;
      }
      const inverse=auditInverse(bank,runs.reset);
      // Only the first changed write is interpretable on a fixed input tape.
      const first={};
      for (const mode of ["frozen","rotate","zero"]) {
        const r=replay(bank,optics,sample.record,sample.survey,mode==="frozen"?"frozen":"reset",mode);
        first[mode]=firstDifference(runs.reset.outputs,r.outputs);
      }
      check(first.frozen===firstDifference(runs.reset.outputs,runs.frozen.outputs),"Prefix vs actual");
      const observedGain=grades[i].reset.flights-grades[i].frozen.flights;
      rows.push({i,observedGain,first,verified,inverse});
    }
    panels.push({group,file,strokes,n,h6:projected(bank,6),summary:summarize(rows),rows});
  }
  const rows=panels.flatMap(p=>p.rows),gates={};
  for (const target of targets) {
    const beatsControls=panels.map(p=>{
      const m=p.summary.all[target];
      return ["frozen","exposure","delayed","rotated"].every(k=>m.online<m[k]);
    });
    const gains=rows.map(r=>r.inverse.all[target].frozen-r.inverse.all[target].online);
    const wins=gains.filter(g=>g>0).length;
    const withoutBest=mean(gains.slice().sort((a,b)=>a-b).slice(0,-1));
    gates[target]={beatsControls,wins,withoutBest,
      keep:beatsControls.every(Boolean) && wins>=6 && withoutBest>0};
  }
  return {gates,summary:summarize(rows),panels};
}

function main(read,write) {
  const result=analyze(read);
  write(JSON.stringify(result,(_,v)=>typeof v==="number"?+v.toPrecision(10):v,2)+"\n");
}

module.exports={practice,prior,project,ridge,solve,mean,scale,dot,arr,check,stride,
  // Pure components reused in offline closed-loop comparisons.
  body,drive,proposal,observe,state,goal,encoder,add,minus:(a,b)=>add(a,b,-1),norm};
if (require.main===module) {
  const {readFileSync}=require("node:fs");
  const {gunzipSync}=require("node:zlib");
  main(path=>{
    const data=readFileSync("artifacts/"+path);
    return JSON.parse((path.endsWith(".gz")?gunzipSync(data):data).toString("utf8"));
  },s=>process.stdout.write(s));
}
