const localURL='http://127.0.0.1:8516/';const {chromium}=require('playwright'),fs=require('fs'),path=require('path')
process.chdir(path.resolve(__dirname,'../Đồ án nhận diện bệnh tôm'))
const log=(...x)=>console.log(new Date().toISOString(),...x)
const test=async()=>{
 const chrome=await chromium.launch({channel:'chrome',headless:true})
 const p=await chrome.newPage({viewport:{width:1480,height:1050}})
 p.setDefaultTimeout(120000)
 let done=false, sockets=0, lost=0, uploads=0,errors=[],times=[]
 p.on('websocket',ws=>{if(ws.url().includes('_stcore/stream')){sockets++;log('ws open');ws.on('close',()=>{log('ws closed',done);if(!done)lost++});ws.on('socketerror',e=>log('socketerror',e))}})
 p.on('pageerror',e=>{errors.push(String(e));log('pageerror',e.message)})
 p.on('response',r=>{if(r.url().includes('upload_file')&&r.request().method()==='PUT')uploads++;if(r.status()>=400) log('http',r.status(),r.url().split('?')[0].slice(0,85))})
 p.on('requestfailed',r=>{if(r.url().includes('upload_file')){errors.push(r.failure());log('failed',r.failure())}})
 let dirs=['data/processed/tiger_shrimp_bd/test','data/versions/D2_ra_soat_2026-12-01/test']
 const lists=dirs.map(d=>fs.readdirSync(d,{recursive:true}).filter(x=>/\.(jpg|jpeg|png)$/i.test(x)).sort().map(x=>path.resolve(d,x)))
 let pool=[];for(let i=0;i<30;i++)pool.push(lists[0][i*15],lists[1][i])
 try{
 await p.goto(''+localURL+'')
 const up=p.locator('input[type=file]').first()
 await up.waitFor({state:'attached'})
 pool.push(...pool);let i=0
 for(const n of [3,6,9,12,3,6,9,12,12,12,12,12,12]){
  const batch=pool.slice(i,i+n);i+=n
  const t=Date.now()
  const tog=p.getByText("Tự lưu khi có dự đoán",{exact:true}); if(await tog.isVisible() && await p.locator("[data-testid=stToggle] input:checked").count()){await tog.click();await p.waitForTimeout(800)} await up.setInputFiles(batch)
  await p.getByText('Hình '+n+' · '+path.basename(batch[n-1]),{exact:true}).first().waitFor()
  const heads=p.getByRole('heading',{name:/^Tôm (sú|thẻ chân trắng).* · /})
  await heads.nth(n-1).waitFor()
  await p.waitForTimeout(900); const count=await heads.count()
  const elapsed=Date.now()-t
  times.push(elapsed)
  log('batch',n,'received',count,'ms',elapsed,'uploads',uploads,'lost',lost)
  if(count!==n||await p.locator('[data-testid=stException]').count())throw Error('wrong count or exception')
  if(i===120)break
  await p.getByRole('tab',{name:/01 · Chọn ảnh/}).first().click()
  await p.getByRole('button',{name:'Xóa tất cả ảnh',exact:true}).click()
  await p.getByRole('button',{name:'Xóa tất cả ảnh',exact:true}).waitFor({state:'hidden'})
 }
 log('complete',JSON.stringify({times,sockets,lost,uploads,errors}))
 }catch(e){log('FAIL',e.message, (await p.locator('body').innerText()).slice(-1250));process.exitCode=1}
 finally{done=true;await chrome.close()}
}
test().catch(e=>{log('ERROR',e);process.exitCode=1})


