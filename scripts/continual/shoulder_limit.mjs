// CL042. Predict unplayed shoulder motion using only the first stroke's feedback.
function report(practice, rapid, rows) {
  const assert = (p, msg) => { if (!p) throw Error(msg) }
  const sum = a => a.reduce((s,x) => s+x,0)
  const mean = a => a.length ? sum(a)/a.length : null
  const rates = Array.from({length:7}, (_,i) => (i+1)/100)
  const best = a => a.indexOf(Math.min(...a))
  const unique = a => [...new Set(a)]
  const byId = d => {
    const bank = new Map()
    for (const [i,id] of d.index.entries()) {
      const t = d.target[i][0]*60, n = Math.floor(t-1)
      const request = d.target[i][8]+(n-t)*d.rate[i][1]
      const start = d.initial[i][1], measured = d.encoder[i][1]
      assert(n>0 && n<32 && Number.isFinite(measured),'missing encoder or bad tick')
      assert(Math.abs(request-measured-d.error[i][1])<1e-10,'clock mismatch')
      if (!bank.has(id)) bank.set(id,[])
      bank.get(id).push({start,request,n,measured,win:d.win[i]})
    }
    return [...bank].map(([id,options]) => ({id,launch:rows[id].launch,options}))
  }
  const a = byId(practice), b = byId(rapid)
  assert(a.length===83 && b.length===25,'archive count')
  const launches = unique(b.map(x=>x.launch))
  assert(!a.some(x=>launches.includes(x.launch)),'launch overlap')
  const missing = rows.flatMap((r,i)=>!r.low && ![...a,...b].some(g=>g.id===i)?[i]:[])
  assert(missing.length===2,'unexpected absence')
  const alternatives = b.filter(g=>g.options.length>1)
  const estimate = ({start,request,n},rate) =>
    rate===null ? request : start+Math.max(-rate*n,Math.min(rate*n,request-start))
  function tracker(role) {
    const cost = [rates.map(()=>0),rates.map(()=>0)], seen = [0,0]
    const bin = x => role==='common' || x.request>=x.start ? 0 : 1
    function learn(x) {
      if ((role==='wins' && !x.win) || (role==='faults' && x.win)) return
      const j = bin(x)
      seen[j]++
      rates.forEach((r,k) => { cost[j][k] += Math.abs(estimate(x,r)-x.measured) })
    }
    function cap(x) {
      if (role==='perfect') return null
      if (typeof role==='number') return role
      const j = bin(x)
      return seen[j]===0 ? .04 : rates[best(cost[j])]
    }
    return {learn,cap}
  }
  function evaluate(groups,model,update) {
    return groups.map(({id,launch,options}) => {
      const estimates = options.map(x=>estimate(x,model.cap(x)))
      const result = {id,launch,estimates,rate:model.cap(options[0])}
      if (update) model.learn(options[0])
      return result
    })
  }
  function stats(groups,records,played=false) {
    const errors = [], items = []
    let count=0, tp=0, fp=0, fn=0, tn=0
    groups.forEach(({id,launch,options},i) => {
      const indices = played ? [0] : options.map((_,j)=>j).slice(1)
      if (!indices.length) return
      const abs = indices.map(j=>{
        const x=options[j], p=records[i].estimates[j]
        const trueLag=x.request-x.measured>=.10, predictedLag=x.request-p>=.10
        if (trueLag) predictedLag ? tp++ : fn++
        else predictedLag ? fp++ : tn++
        count++
        return 1000*Math.abs(x.measured-p)
      })
      errors.push(mean(abs))
      items.push({id,launch,mae:mean(abs)})
    })
    const byLaunch = Object.fromEntries(unique(items.map(x=>x.launch)).map(k=>
      [k,mean(items.filter(x=>x.launch===k).map(x=>x.mae))]))
    return {count,approaches:errors.length,mae:mean(errors),firstFive:mean(errors.slice(0,5)),
            byLaunch,tp,fp,fn,tn,errors}
  }
  function assess(role) {
    let model=tracker(role)
    a.forEach(g=>model.learn(g.options[0]))
    const before=stats(a,evaluate(a,model,false))
    if (role==='reset') model=tracker(role)
    const decisions=evaluate(b,model,role!=='frozen')
    const after=stats(a,evaluate(a,model,false))
    return {before,after,decisions,other:stats(b,decisions),played:stats(b,decisions,true)}
  }
  const methods = Object.fromEntries(['carry','frozen','reset','wins','faults','common','perfect']
    .map(r=>[r,assess(r)]))
  const constants = rates.map(assess)
  methods.fixed=constants[3]
  const k=best(constants.map(d=>d.other.mae))
  methods.hindsight=constants[k]
  const carry=methods.carry
  const comparisons={}
  for (const [name,z] of Object.entries(methods)) {
    if (name==='carry') continue
    const gains = alternatives.map((g,i) => z.other.errors[i]-carry.other.errors[i])
    const score = launches.map(key => sum(gains.filter((_,i)=>alternatives[i].launch===key)))
    const drop=launches[score.indexOf(Math.max(...score))]
    const better=[],worse=[],tied=[]
    b.forEach((g,i)=>g.options.forEach((x,j)=>{
      if (j===0) return
      const u=carry.decisions[i].estimates[j],v=z.decisions[i].estimates[j]
      if (Math.abs(u-v)<1e-12) return
      const gain=Math.abs(v-x.measured)-Math.abs(u-x.measured)
      ;(Math.abs(gain)<1e-12?tied:gain>0?better:worse).push([g.id,j])
    }))
    comparisons[name]={drop,remaining:mean(gains.filter((_,i)=>alternatives[i].launch!==drop)),
                       better,worse,tied}
  }
  const advance=['frozen','reset','fixed','perfect'].every(r=>carry.other.mae<=.9*methods[r].other.mae)
    && ['wins','faults','common'].every(r=>carry.other.mae<methods[r].other.mae)
    && ['reset','frozen'].every(r=>comparisons[r].remaining>0)
    && carry.after.mae<=1.05*carry.before.mae
  return {advance,methods,comparisons,missing,constantErrors:constants.map(z=>z.other.mae),
          bestRate:rates[k],counts:[a,b].map(g=>({launches:unique(g.map(v=>v.launch)).length,
          firstWins:g.filter(v=>v.options[0].win).length,actions:sum(g.map(v=>v.options.length))}))}
}

function verify(report, practice, rapid, rows, results) {
  const check = (a,b) => {
    if (JSON.stringify(a)!==JSON.stringify(b)) throw Error('changed prediction')
  }
  // Perturb every unplayed outcome and reading, maintaining the stored clock identity.
  function change(d, alter) {
    const copy = JSON.parse(JSON.stringify(d))
    copy.index.forEach((id,i)=>{
      if (!alter(d,id,i)) return
      copy.win[i]=!copy.win[i]
      copy.encoder[i][1]+=.7
      copy.error[i][1]-=.7
    })
    return copy
  }
  const unseen=(d,id,i)=>id===d.index[i-1]
  const masked = report(change(practice,unseen),change(rapid,unseen),rows)
  const later = report(practice,change(rapid,(_,id)=>id>=21),rows)
  const stop = results.methods.carry.decisions.findIndex(d=>d.id===21)
  if (stop<1) throw Error('missing test approach')
  for (const [role,z] of Object.entries(results.methods)) {
    if (role==='hindsight') continue
    check(z.decisions,masked.methods[role].decisions)
    check(z.decisions.slice(0,stop+1),later.methods[role].decisions.slice(0,stop+1))
  }
  check(results.missing,[40,54])
  check(results.methods.carry.other.count,335)
  check(results.methods.carry.other.tp,94)
  check(results.methods.carry.other.mae.toFixed(3),'63.652')
  check(results.methods.carry.decisions,results.methods.frozen.decisions)
  check(results.advance,false)
}

function summarize(results) {
  const {methods,comparisons,...rest}=results
  const rows = {}
  for (const [name,z] of Object.entries(methods)) {
    const compact = ({errors,byLaunch,...rest}) => rest
    rows[name] = {
      other:{...compact(z.other),byLaunch:z.other.byLaunch},
      firstAction:compact(z.played),
      revisit:[z.before.mae,z.after.mae],
      chosenRates:z.decisions.map(x=>x.rate),
      comparison:comparisons[name]
    }
  }
  const approachOrder = methods.carry.decisions.map(d=>[d.id,d.launch])
  return {...rest,approachOrder,methods:rows}
}

// From the repository root, run node scripts/continual/shoulder_limit.mjs .venv/bin/python
// The Python subprocess only extracts named arrays from the pinned NumPy archives.
import {execFileSync} from 'node:child_process'
import {readFileSync} from 'node:fs'
import {createHash} from 'node:crypto'

const inputs = {
  'artifacts/cl035_posture_transfer/practice.npz':'d0353830f8ef244a7b5cdeb16fefb725e5931880',
  'artifacts/cl034_redundancy/practice.npz':'422a7f525cad8ebb0ec2c3bd23ed922f1df94746',
  'artifacts/cl028_body_transfer/cases.json':'75f2413e1f690f3faee3803c1de7474784fac775'
}
for (const [path,sha] of Object.entries(inputs)) {
  const data=readFileSync(path)
  const hash=createHash('sha1').update('blob '+data.length+'\0').update(data).digest('hex')
  if (hash!==sha) throw Error('input changed '+path)
}
const loader=`
import numpy as np
import sys,json
def load(f):
    with np.load(f,allow_pickle=False) as d:
        return {k:d[k].tolist() for k in ('index','initial','target','rate','error','encoder','win')}
print(json.dumps([load(path) for path in sys.argv[1:]],allow_nan=False))
`
const [src,dst,labels]=Object.keys(inputs)
const data=JSON.parse(execFileSync(process.argv[2]||'python3',['-c',loader,src,dst],
                                   {maxBuffer:8*1024*1024,encoding:'utf8'}))
const rows=JSON.parse(readFileSync(labels,'utf8')).rows
const results=report(...data,rows)
verify(report,...data,rows,results)
console.log(JSON.stringify(summarize(results)))
