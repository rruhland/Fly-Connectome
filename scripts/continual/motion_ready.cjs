"use strict";
// CL1503. Offline actuator bridge. Send only the quantized public reading
// before requesting each action. Return the dense trajectory after the fork.
const fs = require("node:fs");
const {plant} = require("./recall_plant.cjs");
const {ready, degrees} = require("./delayed_contacts.cjs");
const {quantize} = require("./execution_memory.cjs");
const {minus, scale} = require("./action_identity.cjs");

let buffer = "";
const chunk = Buffer.alloc(32768);
function read() {
  while (!buffer.includes("\n")) {
    const n = fs.readSync(0, chunk, 0, chunk.length, null);
    if (!n) throw new Error("Truncated motor exchange");
    buffer += chunk.toString("utf8", 0, n);
  }
  const end = buffer.indexOf("\n");
  const row = JSON.parse(buffer.slice(0, end));
  buffer = buffer.slice(end + 1);
  return row;
}

function send(data) {
  const bytes = Buffer.from(JSON.stringify(data) + "\n");
  let n = 0;
  while (n < bytes.length) n += fs.writeSync(1, bytes, n, bytes.length-n);
}
for (;;) {
  const task = read();
  if (!task) break;
  const {prefix, sign, alternate, fork} = task;
  const tick = plant((issued, q) => {
    const encoder = scale(minus(q,ready), degrees).map(quantize);
    if (issued === null) {
      send(encoder);
      issued = read();
    }
    return {issued, encoder};
  }, sign, alternate);
  if (!fork) {
    send(prefix.map(u => tick(u)));
  } else {
    for (const u of prefix) tick(u);
    send(Array.from({length:46}, () => tick(null)));
  }
}
