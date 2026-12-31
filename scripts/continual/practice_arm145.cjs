// Audit the exact packed bytes in a local JS context and a disconnected browser.
"use strict";
const fs=require("node:fs");
const assert=require("node:assert/strict");
const path=require("node:path");
const vm=require("node:vm");
const {chromium}=require("playwright");
const [app,folder]=process.argv.slice(2);
const html=fs.readFileSync(app,"utf8");
const fixtures=[1,2,3].map(j=>"artifacts/cl1952_field_receipts/example/00"+j+".json");
const root="artifacts/cl2143_personal_court/";
const scores=JSON.parse(fs.readFileSync(root+"summary.json","utf8"));
const data=JSON.parse(html.match(/id="dataset">([^<]+)</)[1]);
const bytes=Buffer.from(html.match(/id="module">([^<]+)</)[1],"base64");
const modes=["carry","reset","frozen"];
const context={};
vm.runInNewContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],context);
require("./personal_court143.js");

function physics(){
  const studio=context.personalCourt143;
  const cov=studio.histories(data.prior,data.paths);
  const original=new personalCourt143.Court(data,fs.readFileSync(root+"canonical.wasm"));
  const sim=new studio.Court(data,bytes);
  let drops=0,contacts=0,frames=0,intervals=0,worst=0;
  for(const n of [0,10,18])for(const h of [0,1])for(let role=0;role<3;role++){
    const truth=scores.sim[n][h*160][modes[role]];
    for(let i=0;i<8;i++){
      const snap=cov.steps[n],ref=original.room(snap,h,i,role);
      let skill=Array(10).fill(0);
      for(let j=0;j<8;j++){
        const trial=sim.offer(snap,h,i,j,role,skill),e=trial.score[14];
        skill=trial.skill;
        assert.equal(trial.score[1],truth.all[i][j]);
        for(const key of ["skill","score","held","events","physical","readings"]){
          const a=Array.from(trial[key]).flat(),b=Array.from(ref[j][key]).flat();
          assert.deepEqual(a,b);
        }
        const movie=sim.capture(e);
        let prev=trial.physical.subarray(0,26),dist=0;
        const hits=[];
        for(let k=0;k<movie.length;k+=26){
          const after=movie.subarray(k,k+26);
          assert(after[0]>prev[0]);frames++;
          if(k<e*22*26&&after[19]&&after[23]>0)hits.push(after[0]);
          if(k>=e*22*26)dist+=Math.hypot(...[6,7,8].map(j=>after[j]-prev[j]));
          if((k+26)%(22*26)===0&&(k+26)/(22*26)<96){
            const off=(k+26)/22;
            assert.deepEqual(Array.from(after.slice(0,21)),Array.from(trial.physical.slice(off,off+21)));
            intervals++;
          }
          prev=after;
        }
        assert.deepEqual(hits,Array.from(trial.events,v=>v[0]));
        worst=Math.max(worst,Math.abs(1000*dist-trial.held[0]));
        assert(worst<1.e-8);
        drops++;contacts+=hits.length;
      }
    }
  }
  assert.equal(drops,1152);
  return {drops,contacts,frames,intervals,worst};
}

async function playback(){
  const b=await chromium.launch({executablePath:process.env.CHROMIUM||"/usr/bin/chromium",
               args:["--disable-dev-shm-usage"]});
  try{
    const p=await b.newPage({offline:true,viewport:{width:1300,height:960}});
    const requests=[],failures=[];
    p.on("pageerror",e=>failures.push(e.message));
    p.on("console",msg=>{if(msg.type()==="error")failures.push(msg.text());});
    p.on("request",u=>requests.push(u.url()));
    p.setDefaultTimeout(16000);
    await p.setContent(html);
    const label=s=>p.locator(s).textContent();
    const click=s=>p.locator(s).click();
    const input=files=>p.locator("#files").setInputFiles(files);
    const when=(s,v)=>p.waitForFunction(([s,v])=>document.querySelector(s).textContent.includes(v),[s,v]);
    const initial=await label("#results");
    assert.equal(await label("#msg"),"");
    assert.equal(await label("#p0"),"2.35");
    assert.equal(await label("#coast"),"23.9 mm");
    assert.equal(await label("#nGood"),"2");
    await click("#actual");
    assert.match(await label("#readout"),/Recording 18.*2.95.*5.08/);
    await p.selectOption("#joint","2");
    assert.match(await label("#readout"),/Wrist/);
    await click("#prior");
    assert.equal(await label("#p0"),"—");assert.equal(await p.isDisabled("#actual"),true);
    assert.match(await label("#results"),/Carry4150/);
    await click('[data-h="0"]');
    assert.match(await label("#results"),/Carry3620/);
    await p.locator("#learn").focus();
    await p.keyboard.press("ArrowRight");await when("#learned","1 of 18");
    await click("#all");assert.match(await label("#results"),/Carry2610/);
    await click("#results tr:last-child button");assert.match(await label("#viewid"),/Off$/);
    await click("#grid button:nth-child(16)");assert.match(await label("#viewid"),/Setup 2 .* Drop 8/);
    await click("#next");assert.match(await label("#viewid"),/Setup 3 .* Drop 1/);
    await click("#back");
    await click("#peak");assert.equal(await label("#nGood"),"2");
    await click("#clear");
    await click("#events tr:nth-child(2) button");assert.equal(await label("#elapsed"),"0.607 s");
    await click("#play");await when("#play","Pause");
    await p.waitForFunction(()=>parseFloat(document.getElementById("elapsed").textContent)>.65);
    await click("#play");
    await p.locator("#time").focus();await p.keyboard.press("End");
    assert.equal(await label("#state"),"Holding target");
    await input([...fixtures].reverse());await when("#origin","Imported");
    assert.match(await label("#meta"),/2 usable.*111 intervals.*1 skipped/);
    assert.equal(await label("#p0"),"2.77");
    await click("#actual");
    assert.match(await label("#readout"),/Recording 2/);
    await click("#clear");assert.equal(initial,await label("#results"));
    const file=(name,s)=>({name,mimeType:"application/json",buffer:Buffer.from(s)});
    const text=fixtures.map(f=>fs.readFileSync(f,"utf8"));
    await p.evaluate(text=>{
      const group=new DataTransfer();
      text.forEach((s,i)=>group.items.add(new File([s],(i+1)+".json")));
      window.dispatchEvent(new DragEvent("drop",{dataTransfer:group,cancelable:true}));
    },text);
    await when("#origin","Imported");
    const bad=[
      [file("01.json",text[1]),file("02.json",text[0])],
      [file("01.json",text[1]),file("1.json",text[0])],
      [file("private-session-name.json",text[0])],
      [file("004.json",'{"private-tag":1}')],
      Array.from({length:33},(_,j)=>file((j+1)+".json","{}"))
    ];
    for(const batch of bad){
      await input(batch);await when("#msg","rejected");
      assert.equal(await label("#origin"),"Public arm example");
      assert.equal(initial,await label("#results"));
      assert.doesNotMatch(await label("#msg"),/private|001|004/);
      await click("#clear");
    }
    for(const w of [320,381,768,854,1050,1300]){
      await p.setViewportSize({width:w,height:800});
      const ok=await p.evaluate(()=>document.body.scrollWidth<=innerWidth &&
        [...document.querySelectorAll("canvas")].every(c=>c.clientWidth>180&&c.clientHeight>=100));
      assert(ok,"layout "+w);
    }
    assert.deepEqual(failures,[]);
    assert.deepEqual(requests,[]);
    return {chromium:b.version(),rejected:bad.length,network:requests.length,widths:6};
  }finally{await b.close();}
}

(async()=>{
  const verified=physics();
  console.log("Replayed",verified);
  const ui=await playback();
  console.log("Browser",ui);
  const c=process.cpuUsage();
  const summary={verified,ui,fixtures,node:process.version,cpu:(c.user+c.system)/1.e6};
  fs.writeFileSync(path.join(folder,"checked.json"),JSON.stringify(summary,null,2)+"\n",{flag:"wx"});
})().catch(e=>{console.error(e);process.exitCode=1;});
