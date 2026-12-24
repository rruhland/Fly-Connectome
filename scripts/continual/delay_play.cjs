"use strict";
// CL924. Learn only from public pitch angles and accepted reference changes.
const {Motion}=require("./motion_credit.cjs");
const {arr,scale,check}=require("./action_identity.cjs");
const {solve,accumulate,dot}=require("./desk_response.cjs");

class Bank extends Motion {
  constructor(prior,locked) {
    super();
    this.locked=locked;
    const impulse=prior??this.weights;
    this.models=arr(5,d=>{
      const weights=arr(8,i=>i<d?0:impulse[i-d]);
      return {weights,logit:0,A:this.A.map(row=>row.slice()),b:scale(weights,.25)};
    });
    this.combine();
  }
  combine() {
    const peak=Math.max(...this.models.map(m=>m.logit));
    const p=this.models.map(m=>Math.exp(m.logit-peak));
    const z=p.reduce((a,b)=>a+b,0);
    this.weights=arr(8,i=>dot(p,this.models.map(m=>m.weights[i]))/z);
  }
  observe(angle,learn) {
    if(this.last!==null && learn && !this.locked) {
      const y=angle-this.last;
      this.models.forEach((m,d)=>{
        const x=this.inputs.slice().fill(0,0,d);
        m.logit-=.5*((y-dot(x,m.weights))/.20)**2;
        accumulate(m.A,m.b,x,y);
        m.weights=solve(m.A,m.b);
      });
      this.combine();
    }
    this.last=angle;
  }
}
module.exports={Bank};

if(require.main===module) {
  const role=process.env.CL924_ROLE;
  check(["generic","table","locked"].includes(role),"Unknown role");
  const table=JSON.parse(process.env.CL924_TABLE);
  const flight=require("./flight_direction.cjs"),actor=flight.actor;
  flight.actor=(name,calibration,configure)=>actor(name,calibration,c=>{
    configure(c);
    c.tracks=c.tracks.map((_,i)=>new Bank(role==="table"?table[i]:null,role==="locked"));
  });

  // Harness only, identical to the CL902 cold plant.
  const {Plant}=require("./lag_probe.cjs"),advance=Plant.prototype.advance;
  const delay=process.env.CL902_LAG==="1";
  Plant.prototype.advance=function(sent) {
    if(delay && !this.steps.length) this.response=this.response.map(r=>[0,...r]);
    return advance.call(this,sent);
  };
  require("./active_ready.cjs");
}
