"use strict";
// CL756. Match two outcome moments under independent bounded changes.
const {body,check}=require("./action_identity.cjs");
const {ready,degrees}=require("./delayed_contacts.cjs");
const {step}=require("./execution_memory.cjs");
const {effects}=require("./joint_moments.cjs");

const L=8*step, pitchRidge=.35**2, speedRidge=.016**2;
const rates=body(ready).tangent[2].slice(1,4).map(x=>x*30/degrees);

// Gradient and Hessian of the two-dimensional log partition function,
// regularized as in CL739. log(cosh(z)) uses the large-|z| stable form.
function moments(columns,dp,dv,x,y) {
  let aa=pitchRidge,av=0,vv=speedRidge;
  let p=aa*x-dp,v=vv*y-dv;
  let loss=(aa*x*x+vv*y*y)/2-dp*x-dv*y;
  for(const [a,b] of columns) {
    const z=(a*x+b*y)/L,t=Math.tanh(z),w=1-t*t,u=Math.abs(z);
    loss+=L*L*(u+Math.log1p(Math.exp(-2*u))-Math.LN2);
    p+=a*L*t;
    v+=b*L*t;
    aa+=a*a*w;
    av+=a*b*w;
    vv+=b*b*w;
  }
  return {loss,p,v,aa,av,vv};
}

function match(columns,dp,dv) {
  let x=0,y=0;
  for(let i=0;i<32;i++) {
    const {loss,p,v,aa,av,vv}=moments(columns,dp,dv,x,y);
    if(Math.max(Math.abs(p),Math.abs(v))<1e-10) return [x,y];
    const det=aa*vv-av*av;
    check(det>0,"Invalid outcome curvature");
    const dx=(vv*p-av*v)/det,dy=(aa*v-av*p)/det;
    // Backtrack in the two outcome multipliers only. Allow roundoff
    // near the minimum where the loss change is below machine precision.
    const tol=1e-14*(1+Math.abs(loss));
    let f=1;
    while(moments(columns,dp,dv,x-f*dx,y-f*dy).loss>
          loss-.25*f*(p*dx+v*dy)+tol) {
      f/=2;
      check(f>1e-12,"Unable to decrease outcome residual");
    }
    x-=f*dx;
    y-=f*dy;
  }
  throw Error("Bounded moments did not converge");
}

function bounded(weights,history,angle,h,pitch,speed) {
  check(Number.isFinite(h) && h>0,"Invalid arrival interval");
  let p=angle.reduce((a,b)=>a+b,0),v=0;
  const columns=[],current=[];
  weights.forEach((w,i)=>{
    for(let k=0;k<h;k++) {
      const [a,b]=effects(w,h-k),c=[a,b*rates[i]];
      columns.push(c);
      if(k===0) current.push(c);
    }
    history[i].forEach((du,k)=>{
      const [a,b]=effects(w,h+k+1);
      p+=du*(a-effects(w,k+1)[0]);
      v+=du*b*rates[i];
    });
  });
  const [x,y]=match(columns,pitch-p,speed-v);
  const change=current.map(([a,b])=>L*Math.tanh((a*x+b*y)/L));
  return {pending:[p,v],change};
}

module.exports={bounded};
