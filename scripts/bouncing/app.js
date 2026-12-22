"use strict";
const $ = id => document.getElementById(id);
const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
async function post(path, body = {}) {
  const response = await fetch(path, {method:"POST", headers:{"Content-Type":"application/json"},
    body:JSON.stringify(body), signal:AbortSignal.timeout(3000)});
  const data = await response.json();
  if (!response.ok) throw Error(data.error || "Monitor unavailable");
  return data;
}
let running = false, epoch = 0;
const mode = () => $("track").checked ? $("color").value : "preview";
const feeds = ["Tabletop view","Arm view"].map((name, i) => {
  const panel = $("view").content.firstElementChild.cloneNode(true);
  $("views").append(panel);
  const el = tag => panel.querySelector(tag);
  el("h2").textContent = name;
  const ctx = el("canvas").getContext("2d");
  let trail = [], stamp = 0;
  function clear(message) {
    stamp = 0; trail = [];
    ctx.clearRect(0,0,640,480);
    el(".message").hidden = false;
    el(".message").textContent = message;
    el(".rate").textContent = "— fps";
    el("b").textContent = "Idle";
    el("b").className = "";
    el(".position").textContent = "640 × 480";
  }
  function draw(frame, image) {
    el(".message").hidden = true;
    if (frame.stamp - stamp > .2) trail = [];
    stamp = frame.stamp;
    ctx.drawImage(image,0,0);
    el(".rate").textContent = frame.fps.toFixed(1) + " fps";
    const ball = frame.ball;
    el("b").className = ball ? "found" : mode() === "preview" ? "" : "searching";
    el("b").textContent = ball ? "Candidate" : mode() === "preview" ? "Preview" : "Searching";
    el(".position").textContent = ball ? "x " + ball[0] + "   y " + ball[1] + "   r " + ball[2] + " px" : "640 × 480";
    if (!ball) { trail = []; return; }
    const [x,y,r] = ball;
    if (trail.length && Math.hypot(x-trail.at(-1)[0], y-trail.at(-1)[1]) > 140) trail = [];
    trail.push(ball);
    if (trail.length > 12) trail.shift();
    ctx.save();
    ctx.shadowColor = "#001c22"; ctx.shadowBlur = 4;
    ctx.strokeStyle = "#59ffda"; ctx.lineWidth = 2.5;
    ctx.beginPath(); trail.forEach(([tx,ty]) => ctx.lineTo(tx,ty)); ctx.stroke();
    ctx.beginPath(); ctx.arc(x,y,r+5,0,Math.PI*2); ctx.stroke();
    ctx.fillStyle = "white"; ctx.beginPath(); ctx.arc(x,y,2,0,Math.PI*2); ctx.fill();
    ctx.restore();
  }
  async function loop(token) {
    clear("Opening camera…");
    while (running && token === epoch) {
      try {
        const frame = await post("/frame/"+i,{mode:mode(),after:stamp});
        if (token !== epoch) return;
        if (!frame) { clear("Waiting for video…"); update(); continue; }
        const img = new Image();
        img.src = "data:image/jpeg;base64," + frame.jpeg;
        await img.decode();
        if (token !== epoch) return;
        if (frame.mode === mode()) draw(frame,img);
      } catch(e) {
        if (token !== epoch) return;
        clear(e.message); update(); await wait(1200);
      }
      update();
    }
  }
  return {loop,clear,stamp:()=>stamp};
});
function update() {
  const [a,b] = feeds.map(f=>f.stamp());
  $("held").disabled = $("empty").disabled = !(running && a && b);
  $("sync").textContent = !running ? "Cameras off" : a && b ?
    Math.round(Math.abs(a-b)*1000) + " ms read skew" : "Waiting for both views";
}
async function power(on) {
  const token = ++epoch;
  running = on;
  $("power").textContent = on ? "Stop cameras" : "Start cameras";
  $("power").classList.toggle("running",on);
  if (on) feeds.forEach(f=>f.loop(token));
  else {
    feeds.forEach(f=>f.clear("Camera off"));
    post("/stop").catch(()=>{});
  }
  update();
}
$("power").onclick = () => power(!running);
for (const kind of ["empty","held"]) $(kind).onclick = async () => {
  try {
    const saved = await post("/save",{kind});
    $("note").textContent = "Saved " + saved.file + " · " + saved.skew_ms + " ms read skew";
  } catch(e) { $("note").textContent = e.message; }
};
let session = 0;
function unlink() {
  session++;
  $("linked").hidden = true; $("link").hidden = false;
  $("joints").replaceChildren(); $("connection").textContent = "Not linked";
  $("error").textContent = ""; $("owner").value = "";
}
$("unlink").onclick = unlink;
$("link").onsubmit = async event => {
  event.preventDefault();
  const owner = $("owner").value.trim(), key = ++session;
  $("owner").value = ""; $("error").textContent = "";
  $("connection").textContent = "Linking…";
  while (key === session) {
    try {
      const s = await post("/status",{owner});
      if (key !== session) return;
      $("link").hidden = true; $("linked").hidden = false;
      $("connection").textContent = (s.demo ? "Demo" : "SO-101") + " · " +
        (!s.connected ? "Disconnected" : s.fault ? "Fault" : s.moving ? "Moving" :
         s.owned.length ? s.owned.length + " joints held" : "Joints free");
      $("health").textContent = (s.aligned ? "Alignment verified" : "Alignment unverified") +
        " · Agent lease " + (s.lease ? "active" : "off") + " · " +
        (s.observed ? "Last observation " + new Date(s.observed).toLocaleTimeString() : "No observation timestamp");
      $("joints").replaceChildren(...["Pan","Shoulder","Elbow","Wrist flex","Wrist roll","Gripper"].map((label,i)=>{
        const div = document.createElement("div"), name = document.createElement("span"), value = document.createElement("strong");
        name.textContent = label;
        value.textContent = s.angles ? s.angles[i] + "°" : s.raw ? s.raw[i] + " raw" : "—";
        div.append(name,value); return div;
      }));
    } catch(e) {
      if (key !== session) return;
      unlink(); $("error").textContent = e.message; return;
    }
    await wait(400);
  }
};
window.addEventListener("pagehide",()=>{unlink(); if(running) power(false);});
