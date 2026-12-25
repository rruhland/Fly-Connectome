"use strict";
// CL1071. Observe a position or its increment, with the same eight-tap readout.
const {dot,check}=require("./action_identity.cjs");
const {model}=require("./body_diversity.cjs");

class Observer {
  constructor(initial,position) {
    this.position=position;
    this.w=initial.mean.slice();
    this.P=initial.P.map(row=>row.slice());
    this.reset();
  }
  reset(){
    this.u=Array.from({length:9},()=>[0,0,0]);
    this.last=null;
  }
  read(j){return this.w.slice(8*j,8*j+8);}
  observe(q,update=true){
    const x=[0,1,2].map(j=>this.u.slice(0,8).map((u,k)=>u[j]-this.u[k+1][j]));
    const pred=x.map((v,j)=>dot(this.read(j),v));
    if(update && this.last) for(let j=0;j<3;j++){
      // Integrate the predicted changes from the oldest command in the window.
      const offset=this.position==="unit"?this.u[8][j]:0;
      const h=this.position?this.u.slice(0,8).map(u=>u[j]-offset):x[j];
      if(!h.some(Boolean)) continue;
      const y=this.position?q[j]-offset:q[j]-this.last[j];
      const residual=y-dot(this.read(j),h);
      const gain=this.P.map(row=>dot(row.slice(j*8,j*8+8),h));
      const den=1+dot(h,gain.slice(j*8,j*8+8));
      check(den>=1-1e-8,"Invalid covariance");
      for(let k=0;k<24;k++){
        this.w[k]+=gain[k]*residual/den;
        for(let m=0;m<24;m++) this.P[k][m]-=gain[k]*gain[m]/den;
      }
    }
    this.last=q.slice();
    return pred;
  }
  accept(u){this.u.pop();this.u.unshift(u.slice());}
}

const roles=["original","frozen","continuous","position","generic","startup","local","unit"];
function replay({sessions,initial,generic}) {
  return sessions.map(session=>{
    const observers={};
    for(const role of roles.slice(2)) observers[role]=new Observer(
      role==="generic"?generic:initial,role==="unit"?"unit":role!=="continuous");
    return session.map(({prefix,play,origin,reset})=>{
      for(const item of Object.values(observers)) if(reset)item.reset();
      for(const {q,u} of prefix) for(const [role,item] of Object.entries(observers)){
        item.observe(q,role!=="startup" || !item.locked);
        item.accept(u);
      }
      observers.startup.locked=true;
      observers.local=new Observer(initial,true);
      observers.local.u=observers.local.u.map(()=>origin.slice());
      const fresh=model(initial,false),fixed=model(initial,true);
      return play.map(({q,u})=>{
        const row={original:fresh.observe(q),frozen:fixed.observe(q)};
        const relative=u.map((v,j)=>v-origin[j]);
        fresh.accept(relative);fixed.accept(relative);
        for(const [role,item] of Object.entries(observers)){
          row[role]=item.observe(q,role!=="startup");
          item.accept(u);
        }
        return row;
      });
    });
  });
}

module.exports={Observer,replay};
if(require.main===module){
  const input=JSON.parse(require("node:fs").readFileSync(0,"utf8"));
  const results=replay(input);
  process.stdout.write(JSON.stringify({results,files:Object.keys(require.cache),node:process.version}));
}
