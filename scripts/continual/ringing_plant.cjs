"use strict";
// CL993. Simulation only. Controller receives the ordinary encoder observations.
const {plant}=require("./recall_plant.cjs");

function response() {
  let position=0, velocity=0;
  return target=>{
    velocity=.55*velocity+.38*(target-position);
    position+=velocity;
    return position;
  };
}

function ringing(act,sign,alternate) {
  const advance=response();
  let issued;
  const step=plant((packet,q)=>{
    const out=act(packet,q);
    issued=out.issued;
    const internal=issued.slice();
    internal[4]=advance(issued[4]);
    return {...out,issued:internal};
  },sign,alternate);
  return packet=>({...step(packet),issued});
}

module.exports={ringing,response};
if(require.main===module) {
  const {createInterface}=require("node:readline");
  const alternate=process.argv[2]==="alternate";
  createInterface({input:process.stdin}).on("line",line=>{
    const commands=JSON.parse(line);
    const run=sign=>{
      const tick=ringing(issued=>({issued}),sign,alternate);
      return commands.map(command=>tick(command).measured);
    };
    process.stdout.write(JSON.stringify({quiet:run(0),plus:run(1),minus:run(-1)})+"\n");
  });
}
