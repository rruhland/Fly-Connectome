"use strict";
// CL947. Use ordinary leveling movement to predict which past fits apply.
const {check,arr,minus,scale}=require("./action_identity.cjs");
const {solve,dot}=require("./desk_response.cjs");
const {Motion}=require("./motion_credit.cjs");
const {ready,degrees}=require("./delayed_contacts.cjs");

class Level {
  constructor(memory,role) {
    check(["local","pooled","recall"].includes(role),"Bad policy");
    this.past=role==="local"?[]:memory;
    this.live=arr(3,()=>new Motion());
    this.scores=[0,...this.past.map(()=>-Math.log(this.past.length))];
    this.previous=[0,0,0];
    this.role=role;
  }
  observe(angle,accepted) {
    this.live.forEach((m,j)=>{
      if(this.role==="recall" && m.last!==null) {
        const change=angle[j]-m.last;
        const bank=[new Motion().weights,...this.past.map(x=>x[j])];
        bank.forEach((w,i)=>{
          this.scores[i]-=.5*((change-dot(w,m.inputs))/(360/4096))**2;
        });
      }
      m.observe(angle[j],true);
      m.accept(accepted[j]-this.previous[j]);
    });
    this.previous=accepted;
  }
  initialize(targets) {
    const mass=this.scores.map(v=>Math.exp(v-Math.max(...this.scores)));
    const p=scale(mass,1/mass.reduce((a,b)=>a+b));
    targets.forEach((m,j)=>{
      const fit=this.live[j],bank=[m.weights,...this.past.map(x=>x[j])];
      m.A=fit.A.map(row=>row.slice());
      m.b=fit.b.map((x,i)=>x+.25*(dot(p,bank.map(w=>w[i]))-m.weights[i]));
      m.weights=solve(m.A,m.b);
    });
  }
}
module.exports={Level};

if(require.main===module) {
  const memory=JSON.parse(process.env.CL947_MEMORY),role=process.env.CL947_ROLE;
  const flight=require("./flight_direction.cjs"),actor=flight.actor;
  let tracks;
  flight.actor=(name,calibration,configure)=>actor(name,calibration,c=>{
    configure(c);
    tracks=c.tracks;
  });

  // Preserve the original plant. Only these two public vectors are passed
  // during the 30 exchanges after the scripted empty calibration.
  const drive=require("./drive_gain.cjs"),plant=drive.plant;
  drive.plant=(policy,...args)=>{
    const level=new Level(memory,role);
    let counter=0;
    return plant((obs,q)=>{
      const out=policy(obs,q);
      if(counter>=180 && counter<210) {
        check(obs===null,"Unexpected play during Ready");
        level.observe(scale(minus(q,ready),degrees).slice(1,4),out.issued.slice(1,4));
        if(counter===209) level.initialize(tracks);
      }
      counter++;
      return out;
    },...args);
  };
  const {Plant}=require("./lag_probe.cjs"),advance=Plant.prototype.advance;
  const delay=process.env.CL902_LAG==="1";
  Plant.prototype.advance=function(sent) {
    if(delay && !this.steps.length) this.response=this.response.map(r=>[0,...r]);
    return advance.call(this,sent);
  };
  require("./active_ready.cjs");
}
