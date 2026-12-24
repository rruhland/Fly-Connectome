"use strict";
// CL820. Condition one action on body motion, including after the deadline.
const {createInterface}=require("node:readline");
const {create}=require("./tool_update.cjs");
const {configure:departure}=require("./departure_clock.cjs");
const {effects}=require("./joint_moments.cjs");
const {derivative}=require("./face_policy.cjs");
const {lever}=require("./face_response.cjs");
const {check,arr,minus,dot}=require("./action_identity.cjs");
const {solve}=require("./desk_response.cjs");
const filters=require("../../artifacts/cl758_table_tool/prior.json").map(derivative);
const initial=[0,.25,.5,.25,0,0,0,0];

function continuity(w,history,velocity,n,precision) {
  // First difference of the velocity response, with both edges included.
  // A unit change on read k contributes d[j-k] at acceleration j.
  const d=arr(w.length+1,j=>(w[j]??0)-(w[j-1]??0));
  const v=arr(w.length,k=>dot(history,history.map((_,j)=>w[k+j+1]??0)));
  const a=v.map((x,k)=>x-(k?v[k-1]:velocity));
  const ac=arr(d.length,j=>dot(d,d.map((_,k)=>d[k+j]??0)));
  const P=arr(n,k=>arr(n,j=>Number(k===j)+precision*(ac[Math.abs(k-j)]??0)));
  const b=arr(n,k=>-precision*dot(d,d.map((_,j)=>a[j+k]??0)));
  return {P,b};
}

function select(role,out,w,history,h,velocity) {
  const n=Math.ceil(h),target=[out.aim,...filters.map(()=>out.demand)];
  const gap=minus(target,out.pending);
  const cov=target.map((_,j)=>target.map((_,k)=>k!==j?0:k===0?.35**2:.016**2*filters.length));
  const current=arr(3,i=>{
    const u=history[i],a=w[i],cmd=role==="command";
    const {P,b}=continuity(cmd?[1]:role==="fixed"?initial:a,u,cmd?u[0]:velocity[i],n,
                           cmd?.5:role==="zero"?0:4);
    const pitch=arr(n,k=>effects(a,h-k)[0]);
    const rows=[pitch,...filters.map(t=>{
      const response=arr(t.length+a.length-1,j=>dot(t,t.map((_,l)=>a[j-l]??0)));
      return arr(n,k=>effects(response,h-k)[1]*lever[i]*.030);
    })];
    const first=solve(P,arr(n,k=>+(k===0)));
    const gain=rows.map((v,k)=>{
      const c=solve(P,v);
      gap[k]-=dot(c,b);
      rows.forEach((r,j)=>cov[k][j]+=dot(c,r));
      return c[0];
    });
    return {base:dot(first,b),gain};
  });
  const coef=solve(cov,gap);
  return current.map(({base,gain})=>base+dot(gain,coef));
}

function configure(role,e,past,live,control) {
  check(["tail","fixed","command","zero"].includes(role),"Unknown continuity model");
  departure("departure",e,past,live);
  let velocity,previous;
  const add=live.add.bind(live);
  live.add=(now,q,frames)=>{
    velocity=minus(q,previous??q);
    previous=q;
    add(now,q,frames);
  };
  const read=control.readout;
  control.readout=(w,history,angle,h,pitch,speed)=>{
    const out=read(w,history,angle,h,pitch,speed);
    return {...out,change:select(role,out,w,history,h,velocity),velocity};
  };
}
module.exports={continuity,select,configure};
if(require.main===module) {
  let tick;
  createInterface({input:process.stdin}).on("line",line=>{
    const {role,sample}=JSON.parse(line);
    if(role) tick=create({...role,role:"unchanged"},configure.bind(null,role.role));
    process.stdout.write(JSON.stringify(tick(sample))+"\n");
  });
}
