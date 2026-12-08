import {spawn} from 'node:child_process'
import {mkdir, mkdtemp, readFile, stat, writeFile} from 'node:fs/promises'
import {resolve} from 'node:path'
import {pathToFileURL} from 'node:url'
import {setTimeout as sleep} from 'node:timers/promises'
import assert from 'node:assert/strict'

const directory = resolve('validation/etapa6/browser')
await mkdir(directory, {recursive: true})
const output = await mkdtemp(directory + '/execucao-')
const profile = resolve(output, 'profile')
await mkdir(output, {recursive: true})
const browser = spawn('/opt/brave-bin/brave', [
  '--headless', '--no-sandbox', '--disable-gpu', '--disable-background-networking',
  '--disable-component-update', '--no-first-run', '--remote-debugging-port=0',
  '--window-size=1280,1000', '--user-data-dir=' + profile, 'about:blank',
], {stdio: 'ignore'})
let ws
let passed=false
try {
  let port
  for(let i=0;i<80&&!port;i++){
    try {port = (await readFile(resolve(profile,'DevToolsActivePort'),'utf8')).split('\n')[0]}
    catch {await sleep(125)}
  }
  assert(port,'Chromium DevTools did not start')
  const available = await fetch('http://127.0.0.1:'+port+'/json/list').then(r=>r.json())
  ws = new WebSocket(available.find(page=>page.type==='page').webSocketDebuggerUrl)
  const pending = new Map()
  const errors = []
  let nextId = 0
  ws.addEventListener('message',e=>{
    const message = JSON.parse(e.data)
    if(message.method==='Runtime.exceptionThrown') errors.push(message.params)
    if(pending.has(message.id)){
      const {resolve,reject} = pending.get(message.id)
      pending.delete(message.id)
      if(message.error) reject(Error(message.error.message))
      else resolve(message.result)
    }
  })
  await new Promise((resolve,reject)=>{
    ws.addEventListener('open',resolve,{once:true})
    ws.addEventListener('error',reject,{once:true})
  })
  function send(method,params={}){
    const id = ++nextId
    return new Promise((resolve,reject)=>{
      pending.set(id,{resolve,reject})
      ws.send(JSON.stringify({id,method,params}))
    })
  }
  async function evaluate(expression){
    const result = await send('Runtime.evaluate',{expression,returnByValue:true})
    assert(!result.exceptionDetails, JSON.stringify(result.exceptionDetails))
    return result.result.value
  }
  await send('Page.enable')
  await send('Runtime.enable')
  await send('Browser.setDownloadBehavior',{behavior:'allow',downloadPath:output})
  const url = pathToFileURL(resolve('entrega-final/reports/dashboard.html')).href
  await send('Page.navigate',{url})
  for(let i=0;i<80;i++){
    if(await evaluate("document.querySelectorAll('tbody tr').length > 0")) break
    await sleep(125)
  }
  const results = await evaluate(`(() => {
    const id = x => document.getElementById(x)
    const set = (name,value) => {
      id(name).value = value
      id(name).dispatchEvent(new Event('change'))
    }
    const visited = []
    function inspect(label){
      const title = id('sectionTitle').textContent
      const rows = id('tables').querySelectorAll('tbody tr').length
      const embedded = [...id('figures').querySelectorAll('img')].every(img=>img.src.startsWith('data:image/png;base64,'))
      if(!title || !rows || !embedded || !id('details').textContent) throw Error(label)
      visited.push({label,title,rows})
    }
    for (const axis of ['occupancy','ccpp']){
      set('axis',axis)
      set('mode','valid')
      for(const scope of [...id('scope').options].map(o=>o.value)){
        set('scope',scope)
        for(const family of [...id('family').options].map(o=>o.value)){
          set('family',family)
          inspect([axis,scope,family].join('/'))
        }
      }
      set('mode','final')
      for(const part of [...id('part').options].map(o=>o.value)){
        set('part',part)
        inspect([axis,part].join('/'))
      }
      set('mode','legacy')
      inspect(axis+'/legacy')
      set('mode','eda')
      inspect(axis+'/eda')
      set('mode','history')
      inspect(axis+'/history')
      if(!id('tables').textContent.includes('Etapa 6 · entrega final')) throw Error('Histórico final ausente')
      if(axis==='occupancy' && !id('tables').textContent.includes('0,97933')) throw Error('Referência original de Occupancy ausente')
      if(axis==='ccpp' && !id('tables').textContent.includes('3,53760')) throw Error('Benchmark histórico de CCPP ausente')
    }
    set('axis','occupancy')
    set('mode','final')
    set('part','official_later')
    const data=JSON.parse(id('evidence').textContent)
    const expected=data.tasks.occupancy.final.official_later.f1.toLocaleString('pt-BR',
      {minimumFractionDigits:4,maximumFractionDigits:4})
    if(!id('tables').textContent.includes(expected) || !id('tables').textContent.includes('0,97933'))
      throw Error('F1 oficial posterior ou referência histórica ausente')
    id('export').click()
    return visited
  })()`)
  await sleep(900)
  const csvPath = resolve(output,'PGAD-occupancy-final.csv')
  assert((await stat(csvPath)).size>40)
  const csv = await readFile(csvPath,'utf8')
  assert(csv.includes('Precision') && csv.includes('MLP original'))
  assert(errors.length===0,JSON.stringify(errors))
  const png = await send('Page.captureScreenshot',{format:'png'})
  await writeFile(resolve(output,'dashboard.png'),Buffer.from(png.data,'base64'))
  await evaluate(`(() => {
    const id=x=>document.getElementById(x)
    const set=(name,value)=>{id(name).value=value;id(name).dispatchEvent(new Event('change'))}
    set('mode','valid');set('scope','etapa6')
    if(!id('sectionTitle').textContent.includes('Etapa 6')) throw Error('Seleção definitiva ausente')
    return true
  })()`)
  const validation=await send('Page.captureScreenshot',{format:'png'})
  await writeFile(resolve(output,'validacao.png'),Buffer.from(validation.data,'base64'))
  const log=JSON.stringify({views:results.length,download:csvPath,errors,output,results},null,2)
  await new Promise(resolve=>process.stdout.write(log+'\n',resolve))
  passed=true
} finally {
  ws?.close()
  browser.kill('SIGTERM')
  browser.unref()
  if(passed) process.exit(0)
}
