"use strict";
const vm=require("node:vm"),fs=require("node:fs"),path=require("node:path"),assert=require("node:assert/strict");
const page=fs.readFileSync(path.join(__dirname,"..","EchoBounds.html"),"utf8");
const inventory=JSON.parse(page.match(/<script id="data"[^>]*>([\s\S]*?)<\/script>/)[1]);
const nodes={},urls=new Set();
let downloaded="",checked=0;
function element(id){
 const listeners={};
 return {id,dataset:{},hidden:false,innerHTML:"",value:"",attributes:{},textContent:"",
  addEventListener(k,f){listeners[k]=f},
  emit(k,event={}){assert.equal(typeof listeners[k],"function",id+" "+k);return listeners[k](event)},
  setAttribute(k,v){this.attributes[k]=v},querySelectorAll(){return []},querySelector(){return null},
  focus(){},click(){if(this.download){assert(urls.has(this.href));downloaded=this.download}else this.emit("click")}};
}
for(const m of page.matchAll(/\sid="([\w-]+)"/g)){
 assert(!nodes[m[1]],"duplicate "+m[1]);nodes[m[1]]=element(m[1]);
}
const document={
 getElementById(id){assert(nodes[id],"missing "+id);return nodes[id]},
 createElement:()=>element("link")
};
for(const m of page.matchAll(/<label for="([\w-]+)"/g))assert(nodes[m[1]]);
for(const m of page.matchAll(/<input [^>]+value="([^"]+)" id="([\w-]+)"/g))nodes[m[2]].value=nodes[m[2]].defaultValue=m[1];
nodes.data.textContent=JSON.stringify(inventory);
const URL={createObjectURL(){const u="blob:"+checked;urls.add(u);return u},revokeObjectURL(u){urls.delete(u)}};
const runtime=vm.createContext({document,URL,Blob,setTimeout:fn=>fn()});
const source=page.match(/<script>([\s\S]+?)<\/script>/)[1];
vm.runInContext(source+`\nglobalThis.app={p,simulate,signals,rank,lab,csv,current,config,records,advantage};`,runtime);
const {app}=runtime;
function inspect(){
 for(const n of Object.values(nodes))assert(!/NaN|undefined|Infinity|\[object Object\]/.test(String(n.innerHTML)+String(n.textContent)),n.id);
 checked++;
}
function same(x,y,tol=2e-8){assert(Math.abs(x-y)<tol,`${x} differs from ${y}`)}
function selected(i){return {target:{closest:()=>({dataset:{index:String(i),order:String(i)}})}}}
for(const part of ["trial","later"]){
 nodes[part==="trial"?"first":"last"].click();
 for(const band of ["full","apart"]){
  nodes.band.value=band;nodes.band.emit("change");
  for(const other of [false,true]){
   nodes.rival.value=other?"other":"blind";nodes.rival.emit("change");
   const q=inventory.blocks[part],cfg=q.config[band],rec=q.events;
   assert.equal(rec.length,part==="trial"?60:32);
   const usable=rec.filter(r=>r[band]).map(r=>r[band]);
   assert.equal(usable.length,cfg.n);
   const sum=k=>usable.reduce((s,v)=>s+v.loss[k],0);
   same(1-sum(0)/sum(other?2:1),other?cfg.other:cfg.effect);
   same(usable.reduce((s,z)=>s+z.true-z.null,0)/usable.length,cfg.contrast);
   for(const [i,t]of rec.entries()){
    nodes.cells.emit("click",selected(i));assert.equal(app.current().name,t.name);
    assert.equal(nodes["error-panel"].hidden,!t[band]);
    if(t[band]){
     for(const j of [0,1,2])same(t[band].loss[j],t[band].profiles[j].reduce((a,b)=>a+b,0));
     assert.equal((nodes.residual.innerHTML.match(/<rect /g)||[]).length,64);
    }else assert(nodes.reading.textContent.includes(t.reason||t.state));
    inspect();
   }
   nodes.next.click();assert.equal(app.p.index,0);nodes.prev.click();assert.equal(app.p.index,rec.length-1);
   nodes.results.emit("click",selected(2));assert.equal(app.p.index,2);
   const data=app.csv();
   assert.equal(data.length,rec.length);
   for(const r of data)assert.equal(r.split(",").length,11);
   assert(downloaded.endsWith(".csv"));assert.equal(urls.size,0);
  }
 }
}
for(const [id,key]of [["weight","weighted"],["basic","broad_snr"]]){
 nodes["tab-rank"].click();nodes[id].click();
 const v=inventory.ranks[key],r=inventory.blocks.later.events;
 const scores=v.names.map(a=>r.find(x=>x.name===a).apart.true);
 same(scores.slice(0,8).reduce((a,b)=>a+b,0)/8,v.mean);
 same(scores.slice(8).reduce((a,b)=>a+b,0)/17,v.rest);
 for(let i=0;i<25;i++){
  nodes["tab-rank"].click();nodes.rankboxes.emit("click",selected(i));inspect();
  assert(nodes.inspect.textContent.includes(v.names[i]));
  nodes.inspect.click();assert.equal(app.current().name,v.names[i]);assert(!nodes.signals.hidden);
 }
}
nodes["tab-lab"].click();
for(const a of [.35,1,1.58,2.1,3.3])for(const ph of [-.5,0,.46,.5])for(const w of [.06,.16,.48])for(const num of [1,2,6,10]){
 for(const [i,v]of Object.entries({sep:a,phase:ph,width:w,offsets:num}))nodes[i].value=v;
 const {flat,interleaved,one,many}=app.lab();
 assert.equal(interleaved.length,num*10+1);
 for(let i=0;i<flat.length;i++)same(flat[i][1],interleaved[i*num][1],1e-10);
 if(num===1)assert.equal(one,many);
 if(a===3.3&&w<=.16)assert.equal(many,2);
 inspect();
}
nodes.reset.click();assert.equal(nodes.sep.value,"1.58");
console.log("Passed",checked,"states, 92 event records, 477 loss profiles and 8 CSV configurations.");
