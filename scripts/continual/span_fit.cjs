"use strict";
// CL1154. Learn the response of the same joints over overlapping spans.
const {dot,arr,minus,check}=require("./action_identity.cjs");
const {Observer}=require("./position_response.cjs");

class Span extends Observer {
  constructor(initial) {
    super(initial,false);
    this.q=[];
    this.inputs=[];
  }
  sample(q) {
    const x=arr(3,j=>arr(8,k=>this.u[k][j]-this.u[k+1][j]));
    this.q.push(q.slice());
    if(this.q.length>1)this.inputs.push(x);
    if(this.q.length<4) return;
    const change=minus(q,this.q.shift());
    for(let j=0;j<3;j++) {
      const h=arr(8,k=>this.inputs.reduce((s,v)=>s+v[j][k],0));
      if(!h.some(Boolean))continue;
      const gain=this.P.map(row=>dot(row.slice(j*8,j*8+8),h));
      const den=3+dot(h,gain.slice(j*8,j*8+8));
      check(den>=3-1e-8,"Invalid span precision");
      const r=change[j]-dot(this.read(j),h);
      for(let i=0;i<24;i++) {
        this.w[i]+=gain[i]*r/den;
        for(let l=0;l<24;l++)this.P[i][l]-=gain[i]*gain[l]/den;
      }
    }
    this.inputs.shift();
  }
}
module.exports={Span};
