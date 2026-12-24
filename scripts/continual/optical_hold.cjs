"use strict";
// CL852. File-only simulator playback of archived CL845 references.
const {readFileSync}=require("node:fs");
const {plant}=require("./drive_gain.cjs");
const {lever}=require("./face_response.cjs");
const {commands, sign}=JSON.parse(readFileSync(0, "utf8"));
const advance=plant(value=>({issued:value}), sign, true, 1);
process.stdout.write(JSON.stringify({lever, states:commands.map(advance)}));
