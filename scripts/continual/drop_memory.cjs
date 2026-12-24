"use strict";
// CL941. Only completed movement fits travel between activations.
const {Motion}=require("./motion_credit.cjs");
const {dot}=require("./desk_response.cjs");
const {check}=require("./action_identity.cjs");

class Recall extends Motion {
  constructor(archive,role) {
    super();
    check(["recall","uniform","last"].includes(role),"Unknown policy");
    this.role=role;
    this.older=role==="last" ? archive.slice(-1) : archive;
    this.scores=[0,...this.older.map(()=>-Math.log(this.older.length))];
    this.current=this.weights;
    this.combine();
  }
  combine() {
    const peak=Math.max(...this.scores);
    const mass=this.scores.map(s=>Math.exp(s-peak));
    const total=mass.reduce((a,b)=>a+b);
    const bank=[this.current,...this.older];
    this.weights=this.current.map((_,i)=>dot(mass,bank.map(w=>w[i]))/total);
  }
  observe(angle,learn) {
    if(this.last!==null && learn && this.role==="recall") {
      const delta=angle-this.last;
      [this.current,...this.older].forEach((w,i)=>{
        this.scores[i]-=.5*((delta-dot(w,this.inputs))/.20)**2;
      });
    }
    this.weights=this.current;
    super.observe(angle,learn);
    this.current=this.weights;
    this.combine();
  }
}
module.exports={Recall};

if(require.main===module) {
  const history=JSON.parse(process.env.CL941_FITS);
  const role=process.env.CL941_ROLE;
  const flight=require("./flight_direction.cjs"),actor=flight.actor;
  flight.actor=(name,calibration,configure)=>actor(name,calibration,c=>{
    configure(c);
    c.tracks=c.tracks.map((_,i)=>new Recall(history.map(m=>m[i]),role));
  });

  // Same isolated simulator change as CL924, invisible to Recall.
  const {Plant}=require("./lag_probe.cjs"),advance=Plant.prototype.advance;
  const delay=process.env.CL902_LAG==="1";
  Plant.prototype.advance=function(sent) {
    if(delay && !this.steps.length) this.response=this.response.map(r=>[0,...r]);
    return advance.call(this,sent);
  };
  require("./active_ready.cjs");
}
