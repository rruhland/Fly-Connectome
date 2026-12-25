"use strict";
// CL1003. Public quantized angles to the existing nominal body map.
const {pose,ready,degrees}=require("./delayed_contacts.cjs");
const {plant}=require("./recall_plant.cjs");
const {quantize}=require("./execution_memory.cjs");
const {commands,stops,sign,alternate}=JSON.parse(require("node:fs").readFileSync(0,"utf8"));
const tick=plant(issued=>({issued}),sign,alternate);
const trace=commands.map(cmd=>tick(cmd));
const q=stops.map(i=>trace[i-1].measured.map(quantize));
const poses=q.map(row=>pose(row.map((v,j)=>ready[j]+v/degrees)));
process.stdout.write(JSON.stringify({trace,q,poses}));
