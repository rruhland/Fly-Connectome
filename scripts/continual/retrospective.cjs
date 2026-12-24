"use strict";
// CL785. Errors at observed deadlines update the current-action policy.
// This learner has no access to release or collision labels.
const {createInterface}=require("node:readline");
const {arr,check,scale,minus,add,dot}=require("./action_identity.cjs");
const {solve,accumulate,zeros}=require("./desk_response.cjs");
const {Surface,lever}=require("./face_response.cjs");
const {derivative}=require("./face_policy.cjs");
const {coupled,steady}=require("./common_lift.cjs");
const {policy}=require("./shaft_control.cjs");
const {wrap}=require("./lift_interval.cjs");
const {effects}=require("./joint_moments.cjs");
const {clamp,limitWrite,step}=require("./execution_memory.cjs");
const {ready,degrees}=require("./delayed_contacts.cjs");
const {prior}=require("./tool_prior.cjs");
const bank=require("../../artifacts/cl758_table_tool/prior.json");
const response=require("../../artifacts/cl770_response_population/prior.json").map(x=>x.w);
const taps=derivative(prior);
const count=9,dim=count*3;

function initial() {
  return {n:0,A:arr(dim,i=>arr(dim,j=>i===j?1:0)),b:zeros(dim)};
}
function kernels(broken) {
  return response.map((a,i)=>{
    // A permutation changes the credit timing only. Same observer in both.
    const w=broken?a.map((_,k)=>a[(k+5)%a.length]):a;
    const lift=arr(taps.length+w.length-1,k=>
      dot(taps,taps.map((_,j)=>w[k-j]??0))*lever[i]*.030);
    return {w,lift};
  });
}
function interpolate(series,time) {
  const j=Math.floor(time),f=time-j;
  check(j>=0 && (f?j+1:j)<series.length,"Unobserved sample");
  return (1-f)*series[j]+f*(series[j+1]??0);
}

class Retrospective {
  constructor(role,saved) {
    check(["plain","carry","shift"].includes(role),"Bad policy");
    this.role=role;
    this.memory=saved??initial();
    this.theta=solve(this.memory.A,this.memory.b);
    this.kernel=kernels(role==="shift");
    this.old=zeros(3);
    this.pitch=[];
    this.z=[];
    this.speed=[];
    this.frames=[];
    this.target=null;
    this.wait=[];
  }
  observe(angle) {
    this.tick=this.pitch.length;
    this.pitch.push(angle.reduce((a,b)=>a+b));
    this.z.push(dot(angle,lever));
    const dz=arr(taps.length,i=>(this.z[this.tick-i]??0)-(this.z[this.tick-i-1]??0));
    this.speed.push(dot(taps,dz)*.030);
    this.note={updates:[],n:this.memory.n};
    this.current=null;
    if(this.target && this.tick>=this.target.time) {
      this.wait.push(this.target);
      this.target=null;
    }
    while(this.wait.length && this.tick>=this.wait[0].time+.5)
      this.train(this.wait.shift());
    this.note.n=this.memory.n;
  }
  train(target) {
    const obs=[interpolate(this.pitch,target.time),interpolate(this.speed,target.time+.5)];
    const error=minus(obs,[target.aim,target.demand]);
    const predicted=zeros(2),rows=[zeros(dim),zeros(dim)];
    for(const frame of target.frames) {
      const age=target.time-frame.tick;
      check(age>0 && frame.tick<this.tick,"Invalid credit horizon");
      this.kernel.forEach(({w,lift},i)=>{
        const weights=[effects(w,age)[0],effects(lift,age)[1]];
        weights.forEach((g,j)=>{
          predicted[j]+=g*frame.applied[i];
          frame.features[i].forEach((x,k)=>rows[j][count*i+k]+=g*x);
        });
      });
    }
    const label=minus(predicted,error);
    this.note.updates.push({time:target.time,aim:target.aim,demand:target.demand,
                            start:target.frames[0].tick,obs,error,label});
    if(this.role==="plain") return;
    rows.forEach((row,i)=>{
      const s=i?1/.04:1/.8;
      accumulate(this.memory.A,this.memory.b,scale(row,s),label[i]*s);
    });
    this.theta=solve(this.memory.A,this.memory.b);
    this.memory.n++;
  }
  read(raw,history,h,aim,demand) {
    const deadline=this.tick+h;
    // Supersede revisions of this same forecast. Detect a later flight
    // only by an advance in its requested time, never by a contact label.
    if(this.target && deadline>this.target.time+3) {
      this.wait.push(this.target);
      this.target=null;
    }
    const base=limitWrite(add(this.old,raw.change),this.old);
    const change=minus(base,this.old);
    const pending=raw.pending.slice(1).reduce((a,b)=>a+b)/(raw.pending.length-1);
    const features=arr(3,i=>scale([1,h/8,(h/8)**2,demand/.30,aim/3,
                   clamp(pending/.3,-2,2),this.old[i]/3,history[i][0]/(8*step),change[i]/(8*step)],2*step));
    const extra=features.map((row,i)=>clamp(dot(row,this.theta.slice(i*count,(i+1)*count)),-2*step,2*step));
    this.current={base,features,tick:this.tick};
    this.target={time:deadline,aim,demand,frames:this.target?.frames??[]};
    return {...raw,demand,change:add(change,extra)};
  }
  accept(issued) {
    if(this.current) {
      const applied=minus(issued,this.current.base);
      this.target.frames.push({...this.current,applied});
      this.note.applied=applied;
    }
    this.old=issued;
    return this.note;
  }
}

function actor(role,saved) {
  const learner=new Retrospective(role,saved);
  const surface=new Surface("encoder");
  surface.coef=prior;
  const act=policy("drift",(w,history,angle,h,pitch,speed)=>{
    const demand=clamp(speed,-steady,steady);
    const raw=coupled(surface,bank,w,history,angle,h,pitch,demand);
    return learner.read(raw,history,h,pitch,demand);
  });
  function run(obs,q) {
    const angle=scale(minus(q,ready),degrees).slice(1,4);
    surface.add(obs.now,angle,[]);
    learner.observe(angle);
    const out=act(obs,q);
    return {...out,credit:learner.accept(out.issued.slice(1,4))};
  }
  return {run,save:()=>learner.memory};
}
module.exports={Retrospective,actor,initial,kernels};
if(require.main===module) {
  let policy,run;
  createInterface({input:process.stdin}).on("line",line=>{
    const {role,sample}=JSON.parse(line);
    if(role && role!=="save") {
      policy=actor(role.role,role.memory);
      run=wrap(policy.run,role.sign,role.swap);
    }
    process.stdout.write(JSON.stringify(role==="save"?policy.save():run(sample))+"\n");
  });
}
