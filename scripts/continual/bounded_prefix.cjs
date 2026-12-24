"use strict";
// CL756. Saved-prefix diagnostic only. Impact times are for stratification.
const R=__dirname+'/';
const {bounded}=require(R+'bounded_response.cjs');
const {direct,effects}=require(R+'joint_moments.cjs');
const {ready,degrees}=require(R+'delayed_contacts.cjs');
const {body,encoder,add,minus,dot}=require(R+'action_identity.cjs');
const {policy}=require(R+'shaft_control.cjs');
const {limitWrite,step}=require(R+'execution_memory.cjs');
const p=body(ready).tangent[2].slice(1,4).map(x=>x*30/degrees);
const {readFileSync}=require('node:fs');
const {gunzipSync}=require('node:zlib');
const assert=require('node:assert/strict');
const counts={};
let files=0,runs=0,inputs=0;
for (const folder of ['cl751_shaft_repeat','cl753_repeat_settling']) {
 for(let i=0;i<4;i++) {
  files++;
  for(const row of JSON.parse(gunzipSync(readFileSync('artifacts/'+folder+'/part-'+i+'.json.gz')))) {
   if(row.kind==='repeat'||row.role!=='center')continue;
   let old=[0,0,0],j;
   const run=policy("center",(...args)=>{
    const x=direct(...args),y=bounded(...args);
    assert.deepEqual(x.pending,y.pending);
    const [w,history,a,h,pitch,speed]=args;
    const peak=w.reduce((sum,ww,i)=>{
     for(let k=0;k<h;k++)sum+=Math.abs(effects(ww,h-k)[1]*p[i])*8*step;
     return sum;
    },0)+x.pending[1];
    const b=limitWrite(add(old,y.change),old),u=limitWrite(add(old,x.change),old);
    const hit=row.contacts.findIndex(c=>c.time*30>j+1e-8);
    if(hit===1||hit===2){
      const n=hit+1,lead=row.contacts[hit].time*30-j;
      const delta=dot(minus(b,u),p);
      const key=[n,speed>peak?'high':'low',lead>=5?'5+':lead>=3?'3-5':lead>=1?'1-3':'<1'].join(',');
      const group=counts[key]??={n:0,up:0,down:0,s:0};
      group.n++;group.up+=+(delta>1e-12);group.down+=+(delta< -1e-12);group.s+=delta;
    }
    inputs++;
    return x;
   });
   for(const t of row.trace) {
      j=t.i;
      if(row.contacts[2] && j>row.contacts[2].time*30)break;
      const out=run(t.obs,encoder(add(ready,t.measured,1/degrees)));
      assert.deepEqual(JSON.parse(JSON.stringify(out.issued)),t.issued);
      old=out.issued.slice(1,4);
   }
   runs++;
  }
 }
}
console.log({files,runs,inputs});
for (const [k,v] of Object.entries(counts).sort())console.log(k,v.n,v.up,v.down,(v.s/v.n*1000).toFixed(1));
