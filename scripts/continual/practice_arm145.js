// UI for the local practice court. User recordings never leave this closure.
(() => {
  "use strict";
  const $=id=>document.getElementById(id), set=(id,value)=>{$(id).textContent=value;};
  const count=(n,noun)=>n+" "+noun+(n===1?"":"s");
  const clamp=(t,l,r)=>Math.max(l,Math.min(t,r)), mm=y=>Math.round(1000*y);
  const median=a=>{a.sort((p,q)=>p-q);return a.length?(a[(a.length-1)>>1]+a[a.length>>1])*.5:null;};
  const finite=n=>Number.isFinite(n);
  const EASE=["#12604e","#bd6527","#7585a1"];
  const roles=["Carry","Reset","Off"], axes=["Shoulder","Elbow","Wrist"];
  const unavailable="This response is outside the practice model. Try an earlier point or use the example.";
  const invalid="Batch rejected. The public example is back. Use numbered Ready v3 JSON copies from one session.";
  let sim, data, source, h=1, index=0, mode=0, n=0, shots=null, tape=null, trial=null;
  let play=false, raf=0, now=0, duration=0, end=0, time=0, change=0, transfer=0;
  let visibleError="";
  function cell(row,value,tag="td"){
    const el=document.createElement(tag);
    if(value instanceof Node) el.append(value);else el.textContent=value;
    row.append(el);return el;
  }
  function button(label,fn){
    const b=document.createElement("button");b.textContent=label;b.addEventListener("click",fn);return b;
  }
  function panelStats(panel){
    const moved=panel.filter(r=>r.score[13]<96);
    return {n:[1,2,3].map(k=>panel.filter(r=>r.score[1]>=k).length), coast:median(moved.map(r=>r.held[0]))};
  }
  function fit(paths,batch){
    const sample=personalCourt143.histories(data.prior,paths);
    if (!sample.steps.every(s=>finite(s.delay)&&s.response.every(finite))) throw Error("model");
    return {...sample,batch,paths};
  }
  function display(model){
    pause();clearTimeout(change);
    source=model;trial=null;graph(false);
    index=0;mode=0;h=1;
    const t=source.batch,N=source.records.length;
    set("origin",t?(t.synthetic?"Imported synthetic session":"Your local session"):"Public arm example");
    if(t){
      set("meta",t.eligible+" usable of "+t.files+" files · "+t.intervals+" intervals · "+t.skipped+" skipped");
      set("issueList",t.offers.map(x=>"File "+x.index+" · "+(x.reason||count(x.intervals,"interval"))).join("\n"));
    }else{
      set("meta","18 recordings · 395 measured intervals");
      set("issueList","");
    }
    $("learn").max=N;$("learn").disabled=!N;
    setCount(N);
  }
  function showExample(){
    transfer++;$("files").value="";
    visibleError="";
    display(fit(data.paths,null));
  }
  function sliderValue(x){
    n=x;$("learn").value=n;
    const N=source.records.length;
    set("learned",n+" of "+N);
    $("prior").disabled=n===0;$("all").disabled=n===N;
    graph($("actual").getAttribute("aria-pressed")==="true");
    const chunk=source.records.slice(0,n);
    const k=chunk.reduce((v,r)=>v+r.errors[0].length,0);
    for(let m=0;m<3;m++){
      const mae=k?chunk.reduce((v,r)=>v+r.mae[m]*r.errors[0].length,0)/k:0;
      set("p"+m,k?mae.toFixed(2):"—");
    }
    set("lag",(1000*source.steps[n].delay).toFixed(2)+" ms");
    set("basis",n?"Mean over "+count(k,"interval")+". Each recording was predicted before updating.":"Starting from table tennis. Add a recording to evaluate its prediction.");
    plotHistory();
  }
  function setCount(x){
    clearTimeout(change);pause();
    sliderValue(x);simulate();
  }
  function simulate(){
    clearTimeout(change);pause();
    for(const b of $("height").children) b.setAttribute("aria-pressed",String(+b.dataset.h===h));
    try{
      const state=source.steps[n];
      if (!state.valid) throw Error("model");
      shots=roles.map((_,k)=>sim.panel(state,h,k));
      set("msg",visibleError);
      results();
      select(index,true);
    } catch {unusable();}
  }
  function unusable(){
    pause();trial=null;tape=null;shots=null;
    set("msg",unavailable);set("state","Unavailable");
    for(const id of ["viewid","heads","elapsed","results","events","markers","grid","why","readout"])set(id,"");
    for(const id of ["nHits","nGood","coast"])set(id,"—");
    for(const id of ["view","trace"])$(id).getContext("2d").clearRect(0,0,$(id).width,$(id).height);
    disable(true);
  }
  function disable(flag){
    for(const k of ["play","time","back","next","peak","joint","speed"])$(k).disabled=flag;
  }
  function results(){
    const table=$("results");table.replaceChildren();
    shots.forEach((panel,k)=>{
      const row=table.insertRow(),stats=panelStats(panel);
      const b=button(roles[k],()=>{
        if(!shots)return;
        mode=k;results();select(index,false);
        $("results").rows[k].querySelector("button").focus({preventScroll:true});
      });
      b.setAttribute("aria-pressed",String(k===mode));if(k===mode)row.className="active";
      cell(row,b);
      for(const value of stats.n) cell(row,value);
      cell(row,stats.coast===null?"—":stats.coast.toFixed(1)+" mm");
    });
    const grid=$("grid");grid.replaceChildren();
    shots[mode].forEach((r,j)=>{
      const k=r.score[1];
      const b=button(String(k),()=>select(j,false));
      b.dataset.v=Math.min(3,k);
      b.title="Setup "+(r.room+1)+", drop "+(r.offer+1)+", "+count(k,"powered bounce");
      b.setAttribute("aria-label",b.title);grid.append(b);
    });
  }
  function clipTime(x){
    time=clamp(x,0,duration);
    $("time").value=mm(time);
    draw();
  }
  function select(j,start){
    if (!shots) return;
    pause();
    index=(j+64)%64;
    const r=shots[mode][index],prev=r.offer?shots[mode][index-1].skill:Array(10).fill(0);
    try{
      // Reissue only the selected drop on its original incoming memory. Replay
      // the issued offsets on a separate court for the dense visual marks.
      const p=sim.offer(source.steps[n],h,r.room,r.offer,mode,prev);
      if (p.score.some((a,i)=>a!==r.score[i])) throw Error("repeat");
      tape=sim.capture(r.score[14]);
    }catch {unusable();return;}
    trial=r;end=r.score[14]/30;duration=end+.5;
    disable(false);
    $("time").max=mm(duration);
    [...$("grid").children].forEach((b,k)=>b.setAttribute("aria-pressed",String(k===index)));
    set("nHits",r.events.length);set("nGood",r.score[1]);
    set("coast",r.held[0].toFixed(1)+" mm");
    set("viewid","Setup "+(r.room+1)+" / Drop "+(r.offer+1)+" · "+roles[mode]);
    set("heads",n?count(n,"recording"):"Table prior");
    const ev=$("events");ev.replaceChildren();
    const marks=$("markers");marks.replaceChildren();
    const good=r.score[1];
    r.events.forEach(([when,speed,gap],i)=>{
      const row=ev.insertRow(),b=button(when.toFixed(3)+" s",()=>{pause();clipTime(when);});
      cell(row,b);cell(row,mm(speed)+" mm/s");cell(row,mm(gap)+" mm");
      const status= i===0?"First touch":i<=good?"Powered":i>good+1?"After break":speed<=.05?"Low speed":"Low rise";
      const tag=cell(row,status);
      if(i>0&&i<=good)tag.className="ok";
      const mark=document.createElement("i");
      mark.style.left=(when*100/duration)+"%";marks.append(mark);
    });
    if(!r.events.length)cell(ev.insertRow(),"No contact in the scoring window").colSpan=4;
    let why;
    if(r.score[13]===96) why="No usable rising cue arrived. The controller never moved.";
    else if(r.events.length<2) why="The first impact earns no credit. No second contact in the scoring window.";
    else if(good+1<r.events.length){
      const v=r.events[good+1],speed=mm(v[1]),z=mm(v[2]);
      why="Contact "+(good+2)+" ended the run. "+(v[1]<=.05?"Upward face speed was "+speed+" mm/s.":"Rise and separation reached just "+z+" mm together.");
    }else why="Every contact after the first qualified. No further contact before scoring ended.";
    set("why",why);
    clipTime(start?0:Math.min(time,duration));
  }
  function pause(){
    play=false;cancelAnimationFrame(raf);set("play","Play");
    $("play").setAttribute("aria-label","Play simulation");
  }
  function animate(t){
    if (!play||!trial)return;
    const elapsed=Math.max(0,(t-now)*.001);
    now=t;clipTime(time+elapsed*Number($("speed").value));
    if(time>=duration)pause();else raf=requestAnimationFrame(animate);
  }
  function toggle(){
    if(play){pause();return;}
    if(!trial)return;
    if(time>=duration-.0001)clipTime(0);
    play=true;set("play","Pause");$("play").setAttribute("aria-label","Pause simulation");
    now=performance.now();raf=requestAnimationFrame(animate);
  }
  function surface(id){
    const v=$(id),w=v.clientWidth,h=v.clientHeight;
    const s=clamp(window.devicePixelRatio||1,1,3);
    if(v.width!==Math.ceil(w*s)||v.height!==Math.ceil(h*s)){
      v.width=Math.ceil(w*s);v.height=Math.ceil(h*s);
    }
    const g=v.getContext("2d");g.setTransform(s,0,0,s,0,0);g.clearRect(0,0,w,h);
    g.lineCap="round";g.lineJoin="round";
    return [g,w,h];
  }
  function line(g,points,color,stroke=1,dash=[]){
    if(!points.length)return;
    g.beginPath();g.strokeStyle=color;g.lineWidth=stroke;g.setLineDash(dash);
    g.moveTo(...points[0]);for(let i=1;i<points.length;i++)g.lineTo(...points[i]);
    g.stroke();g.setLineDash([]);
  }
  function circle(g,x,y,r,color,stroke,edge=1){
    g.beginPath();g.arc(x,y,r,0,Math.PI*2);g.fillStyle=color;g.fill();
    if(stroke){g.lineWidth=edge;g.strokeStyle=stroke;g.stroke();}
  }
  function type(g,x,y,label,color="#61766b",align="left",size=11){
    g.fillStyle=color;g.font=size+"px ui-monospace,Consolas,monospace";
    g.textAlign=align;g.fillText(label,x,y);
  }
  function plotHistory(){
    const [g,w,H]=surface("history"),a=source.records,N=a.length;
    if(!N){type(g,w/2,H/2,"No eligible intervals","#63796d","center");return;}
    const top=Math.max(4,Math.ceil(Math.max(...a.flatMap(v=>v.mae))/2)*2);
    const x=i=>28+(w-40)*(N<2?.5:i/(N-1)),y=v=>H-20-(H-30)*v/top;
    if(n<N){
      g.fillStyle="#edf1ee";const from=n?(x(n-1)+x(n))/2:24;
      g.fillRect(from,5,w-from-2,H-20);
    }
    for(let t=0;t<=2;t++){
      const b=top*t/2;
      type(g,19,y(b)+4,b,"#67796f","right",10);line(g,[[25,y(b)],[w-3,y(b)]],"#d5dfd9");
    }
    for(const j of [2,1,0]){
      const pts=a.map((r,i)=>[x(i),y(r.mae[j])]);
      line(g,pts,EASE[j],j?1.4:2.4,j===2?[3,3]:[]);
      pts.forEach(([X,Y],i)=>circle(g,X,Y,i===n-1?3.8:j===0?2:1.25,EASE[j],i===n-1?"white":null));
    }
    for(const i of new Set([0,Math.floor(N/2),N-1])){
      if(N<5&&i!==0&&i!==N-1)continue;
      type(g,x(i),H-4,i+1,"#67796f","center",10);
    }
    if(n)line(g,[[x(n-1),5],[x(n-1),H-17]],"#45736766",1.1,[2,4]);
  }
  function recording(){
    const [g,w,H]=surface("trace"),a=+$("joint").value,r=source.records[n-1],p=source.paths[n-1];
    const D=p.sampled.at(-1)-p.sampled[0],x=t=>31+(w-50)*t/D;
    const plots=[p.positions.map(y=>y[a]),...r.predictions.slice(0,2).map(p=>[0,...p.map(v=>v[a])])];
    const edge=5*Math.max(1,Math.ceil(Math.max(...plots.flat().map(Math.abs))/5));
    const y=v=>8+(H-33)*(.5-.5*v/edge);
    for(const v of [-edge,0,edge]){
      line(g,[[x(0),y(v)],[x(D),y(v)]],v?"#d9e1db":"#bdccbf");
      type(g,25,y(v)+3,String(v),"#63796d","right",10);
    }
    for(let i=0;i<=4;i++)type(g,x(i*D/4),H-4,(i*D/4).toFixed(2)+"s","#63796d","center",10);
    for(const k of [2,1,0]){
      const points=plots[k].map((z,i)=>[x(p.sampled[i]-p.sampled[0]),y(z)]);
      line(g,points,[EASE[0],"#d97936",EASE[2]][k],k===0?2:1.7,k===2?[4,3]:[]);
      if(k===0)for(const xy of points)circle(g,...xy,2,EASE[0]);
    }
    const mae=k=>r.errors[k].reduce((m,v)=>m+v[a],0)/r.errors[k].length;
    set("readout","Recording "+n+" · "+axes[a]+" error "+mae(0).toFixed(2)+" vs frozen "+mae(1).toFixed(2)+" counts");
  }
  function graph(value){
    $("actual").disabled=n===0;
    const real=n>0&&value;
    $("virt").setAttribute("aria-pressed",String(!real));
    $("actual").setAttribute("aria-pressed",String(real));
    $("simKey").hidden=real;$("actualKey").hidden=!real;
    if(trial)trace();
  }
  function trace(){
    if($("actual").getAttribute("aria-pressed")==="true"&&n>0){recording();return;}
    const [g,w,H]=surface("trace"),a=+$("joint").value,j=trial.score[14],u=trial.readings;
    const x=t=>31+(w-46)*t/duration;
    const endX=x(end),q=[[0,trial.physical[2+a]]],goal=[[0,0]];
    for(let k=0;k<j;k++){
      const before=u[k*26+14+a];
      goal.push([k/30,before], [k/30,before+u[k*26+23+a]]);
    }
    goal.push([duration,goal.at(-1)[1]]);
    for(let k=0;k<tape.length;k+=26)q.push([tape[k],tape[k+2+a]]);
    const extent=Math.max(40,Math.ceil(Math.max(...q.map(pt=>Math.abs(pt[1])))/10)*10);
    const y=v=>8+(H-33)*(.5-.5*v/extent);
    g.fillStyle="#e6efe9";g.fillRect(endX,4,x(duration)-endX,H-24);
    for(const v of [-extent,0,extent]){
      line(g,[[x(0),y(v)],[x(duration),y(v)]],v?"#d9e1db":"#bdccbf");
      type(g,24,y(v)+3,String(v),"#63796d","right",10);
    }
    const step=w<420?.5:.25;
    for(let k=0;k<duration-.05;k+=step)type(g,x(k),H-4,k.toFixed(2)+"s","#63796d","center",10);
    for(const [s,m,c] of [[goal,1.65,"#d97936"],[q,2,EASE[0]]]){
      line(g,s.map(([t,v])=>[x(t),y(v)]),c,m);
    }
    line(g,[[x(time),3],[x(time),H-22]],"#123b3180",1,[2,3]);
    const obs=frame(time)[2+a];
    circle(g,x(time),y(obs),4,EASE[0],"white",1.5);
    const k=clamp(Math.floor(time*30),0,j-1);
    const target=u[k*26+14+a]+u[k*26+23+a];
    set("readout",axes[a]+" · target "+target+" · observed "+obs.toFixed(1)+" counts");
  }
  function frame(t){
    let lo=0,hi=tape.length/26;
    while(lo<hi){
      const m=(lo+hi)>>>1;
      if(tape[m*26]<=t+1e-10)lo=m+1;else hi=m;
    }
    return lo?tape.subarray(26*(lo-1),26*lo):trial.physical.subarray(0,26);
  }
  function geometry(inputs,pose){
    // Pitch linkage projected onto the y-z plane. The camera view is a
    // diagram. Preserve the simulated centers of the paddle and ball.
    const rad=2*Math.PI/4096,pan=inputs[0]+pose[1]*rad,l=-Math.sin(pan),v=Math.cos(pan);
    const z=[0,0],joints=[z];let angle=0;
    const parts=[];
    for(let i=0;i<3;i++){
      angle-=inputs[1+i]+pose[2+i]*rad;
      const c=Math.cos(angle),s=Math.sin(angle);
      const b=[v*c,s],d=[-v*s,c];
      parts.push(b,d);
      const b0=inputs[15+4*i],d0=inputs[17+4*i];
      joints.push(b.map((val,k)=>val*b0+d[k]*d0+joints[i][k]));
    }
    const roll=inputs[4]+pose[5]*rad,co=Math.cos(roll),sn=Math.sin(roll);
    const side=parts[5],m=joints.at(-1);
    const offset=side.map((a,k)=>m[k]+inputs[27]*((k?0:l)*co+a*sn)+inputs[29]*(-(k?0:l)*sn+a*co));
    return joints.map(p=>p.map((a,k)=>a-offset[k]+pose[7+k]));
  }
  function scene(){
    const [g,w,H]=surface("view"), v=frame(time),p=data.physical[h][trial.room][trial.offer];
    const joints=geometry(p,v);
    const top=h?.46:.32,bottom=-.363;
    const s=Math.min((H-31)/(top-bottom),(w-43)/.80);
    const ox=w*.5+.173*s,oy=H*.5-5+(top+bottom)*.5*s;
    const xy=(x,z)=>[ox+x*s,oy-z*s],wp=(a)=>xy(...a);
    const grad=g.createLinearGradient(0,0,w,H);
    grad.addColorStop(0,"#123c35");grad.addColorStop(1,"#0b2926");
    g.fillStyle=grad;g.fillRect(0,0,w,H);
    for(let i=-20;i<=20;i++){
      const [x,y]=xy(i/10,i/10);
      line(g,[[x,0],[x,H]],"#b7d6c214",1);
      line(g,[[0,y],[w,y]],"#b7d6c214",1);
    }
    line(g,[[0,oy],[w,oy]],"#9fdbb74f",1,[4,6]);
    if(w>405){
      for(let i=-2;i<=(h?4:2);i+=2){
        const y=xy(0,i*.1)[1];if(y>47&&y<H-28)type(g,w-14,y-5,i*10+" cm","#9abfae","right",10);
      }
    }
    // Draw a base and tapered links through the reconstructed joints.
    const [a,b,c]=joints.map(wp), d=xy(v[7],v[8]);
    const w0=clamp(s*.043,11,19);
    const Y=Math.min(H-36,a[1]+s*.064);
    line(g,[[a[0]-w0*1.9,Y],[a[0]+w0*1.9,Y]],"#77958c",7);
    line(g,[[a[0],Y-2],a],"#98aead",2.3*w0);
    function link(from,to,j,r){
      const dx=to[0]-from[0],dy=to[1]-from[1],length=Math.hypot(dx,dy)||1;
      const side=[-dy/length,dx/length];
      const point=(p,d)=>p.map((v,k)=>v+side[k]*d);
      const p=[point(from,-j),point(to,-r),point(to,r),point(from,j)];
      const gg=g.createLinearGradient(...p[0],...p[3]);gg.addColorStop(0,"#e1e8df");
      gg.addColorStop(.42,"#f3f2e8");gg.addColorStop(.9,"#becfca");gg.addColorStop(1,"#9dabac");
      g.beginPath();g.moveTo(...p[0]);p.slice(1).forEach(z=>g.lineTo(...z));
      g.closePath();g.fillStyle=gg;g.fill();
      line(g,[p[0],p[1]],"#ffffff94",1.3);
    }
    link(a,b,w0,w0*.64);link(b,c,w0*.74,w0*.62);
    const connect=[c[0]+.52*(d[0]-c[0]),c[1]+.52*(d[1]-c[1])];
    link(c,connect,w0*.62,w0*.37);
    line(g,[connect,d],"#ac8058",Math.max(5,s*.021));
    line(g,[connect,d],"#d3a574",Math.max(3,s*.012));
    for(const [i,o] of [a,b,c].entries()){
      const r=w0*(1.06-i*.14);
      circle(g,...o,r,"#eaf0e9","#aabeb8",1.2);
      circle(g,...o,r*.66,"#1b302e","#527369",1);
      circle(g,...o,r*.21,"#abbbb6");
    }
    const pad=(f,y)=>xy(v[7]+f*.076*v[11]+y*v[10],v[8]-f*.076*v[10]+y*v[11]);
    line(g,[pad(-1,-.002),pad(1,-.002)],"#eea26b",Math.max(5,s*.015));
    line(g,[pad(-1,.005),pad(1,.005)],"#e75937",Math.max(2.6,s*.0075));
    const path=[];
    for(let t=Math.max(0,time-.155);t<time;t+=1/600){
      const k=frame(t);if(k[19])path.push(xy(k[13],k[14]));
    }
    if(v[19])path.push(xy(v[13],v[14]));
    line(g,path,"#ffc77b96",2,[3,4]);
    const ball=xy(v[13],v[14]),radius=.020*s;
    if(v[19]){
      const bg=g.createRadialGradient(ball[0]-.4*radius,ball[1]-.45*radius,0,...ball,radius);
      bg.addColorStop(0,"#fff7d0");bg.addColorStop(.48,"#ffb457");bg.addColorStop(1,"#e97827");
      circle(g,...ball,radius,bg,"#ffd6a2",.85);
    }
    const hit=trial.events.find(e=>time>=e[0]&&time-e[0]<.07);
    if(hit){
      const u=frame(hit[0]),rate=(time-hit[0])/.07;
      circle(g,...xy(u[13],u[14]),radius*(1+rate*1.5),"transparent","rgba(255,213,147,"+(.8*(1-rate))+")",1.6);
    }
    if(w>=455){
      const center=[w-97,76],size=29;
      circle(g,...center,size+10,"#143831d0","#8dbaaa40",1);
      circle(g,...center,size,"#255048","#b8cebd80",1);
      line(g,[[center[0]-size,76],[center[0]+size,76]],"#c9f2d63f");
      line(g,[[center[0],76-size],[center[0],76+size]],"#c9f2d63f");
      const off=[(v[13]-v[7])*size/.076,-(v[12]-v[6])*size/.076];
      const len=Math.hypot(...off);
      if(v[19]&&len<size+7)circle(g,...center.map((a,i)=>a+off[i]),size*.020/.076,"#ffbb65");
      type(g,...[center[0],126],"From above","#b7cec1","center",10);
    }
    const state=time>=end?"Holding target":time<trial.score[13]/30?
        "Waiting for vision":trial.readings[26*Math.floor(time*30)+1]?"New image":"Using last image";
    set("state",state);set("elapsed",time.toFixed(3)+" s");
  }
  function draw(){if(trial){scene();trace();}}
  async function ingest(files){
    pause();clearTimeout(change);
    const token=++transfer;
    set("msg","Checking local copies…");
    try{
      const limit=32*1024*1024;
      if(!files.length||files.length>32||files.some(f=>f.size>limit)||
          files.reduce((s,f)=>s+f.size,0)>2*limit)throw Error("size");
      const names=files.map(f=>{
        if(!/^[0-9]{1,15}\.json$/.test(f.name))throw Error("name");
        return Number(f.name.slice(0,-5));
      });
      if(new Set(names).size!==files.length)throw Error("order");
      const sorted=files.map((f,j)=>[names[j],f]).sort((a,b)=>a[0]-b[0]);
      const texts=[];
      const decode=new TextDecoder("utf-8",{fatal:true});
      for(const [,f] of sorted){
        if(token!==transfer)return;
        texts.push(decode.decode(await f.arrayBuffer()));
      }
      if(token!==transfer)return;
      const batch=readyPath144.review(texts);
      const model=fit(batch.paths,batch);
      batch.paths=[];visibleError=batch.eligible?"":"No usable intervals. Showing the unadapted table prior.";
      display(model);
    }catch{
      if(token!==transfer)return;
      showExample();visibleError=invalid;set("msg",invalid);
    }
  }
  function setup(){
    $("info").onclick=()=>{$("explain").focus();};
    $("open").onclick=()=>$("files").click();
    $("files").onchange=()=>{
      const files=Array.from($("files").files);$("files").value="";
      if(files.length)ingest(files);
    };
    $("clear").onclick=showExample;
    $("learn").oninput=()=>{
      clearTimeout(change);pause();sliderValue(+$("learn").value);
      change=setTimeout(simulate,105);
    };
    $("prior").onclick=()=>setCount(0);
    $("all").onclick=()=>setCount(source.records.length);
    for(const b of $("height").children)b.onclick=()=>{h=Number(b.dataset.h);simulate();};
    $("time").oninput=()=>{pause();clipTime(+$("time").value/1000);};
    $("play").onclick=toggle;
    $("next").onclick=()=>select(index+1,true);
    $("back").onclick=()=>select(index-1,true);
    $("peak").onclick=()=>{
      if(!shots)return;
      const panel=shots[mode],best=Math.max(...panel.map(r=>r.score[1]));
      select(panel.findIndex(r=>r.score[1]===best),true);
    };
    $("joint").onchange=draw;
    $("virt").onclick=()=>graph(false);
    $("actual").onclick=()=>graph(true);
    window.addEventListener("resize",()=>{if(source)plotHistory();draw();});
    document.addEventListener("visibilitychange",()=>{if(document.hidden)pause();});
    window.addEventListener("dragover",e=>{e.preventDefault();$("drop").hidden=false;});
    window.addEventListener("dragleave",e=>{if(!e.relatedTarget)$("drop").hidden=true;});
    window.addEventListener("drop",e=>{
      e.preventDefault();$("drop").hidden=true;ingest(Array.from(e.dataTransfer.files));
    });
    showExample();
  }
  try{
    data=JSON.parse($("dataset").textContent);
    const bin=Uint8Array.from(atob($("module").textContent.trim()),a=>a.charCodeAt(0));
    sim=new personalCourt143.Court(data,bin);setup();
  }catch{
    set("msg","Could not start the offline simulation. Use a current browser that supports JavaScript and WebAssembly.");
    document.querySelectorAll("input,button,select").forEach(k=>k.disabled=true);
  }
})();
