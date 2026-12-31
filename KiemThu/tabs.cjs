const localURL='http://127.0.0.1:'+(require('fs').existsSync(require('path').resolve(__dirname,'../Đồ án nhận diện bệnh tôm/work/server_pid.json'))?(JSON.parse(require('fs').readFileSync(require('path').resolve(__dirname,'../Đồ án nhận diện bệnh tôm/work/server_pid.json'),'utf8')).port||8502):8502)+'/';
const {chromium}=require('playwright');
(async()=>{
const b=await chromium.launch({channel:'chrome',headless:true});
try{
const p=await b.newPage({viewport:{width:1440,height:960}});p.setDefaultTimeout(90000)
const errs=[];p.on('pageerror',e=>errs.push(e.message));p.on('response',r=>{if(r.status()>=400&&r.url().startsWith(''+localURL+''))errs.push(r.status())})
await p.goto(''+localURL+'?xem=demo-tom-the')
await p.getByText(/Điểm phân loại bệnh theo loài dự đoán/).first().waitFor()
console.log((await p.locator('body').innerText()).split('\n').filter(x=>x.includes('IMNV')||x.includes('Điểm phân loại bệnh theo loài')).slice(0,4))
for(const name of ['Công cụ','Kiến thức','Hiệu năng','Phân tích ảnh']){
 const t=p.getByRole('tab',{name:new RegExp(name)}).first()
 await t.click()
 const panel=p.getByRole('tabpanel',{name:new RegExp(name)}).first()
 await panel.waitFor()
 await panel.getByRole('heading').first().waitFor({timeout:20000})
 console.log(name,(await panel.innerText()).slice(0,120))
 if(await p.locator('[data-testid=stException]').count())throw Error('streamlit exception')
}
console.log('errors',errs)
}finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
