"use strict";
const $=id=>document.getElementById(id);
const db=JSON.parse($("data").textContent);
const tick=.98304,good="#00675e",bad="#ab4322";
const p={cohort:"trial",band:"apart",who:1,index:0,tab:"signals",ranking:"weighted",rankIndex:0};
const fixed=(x,n=3)=>Number(x).toFixed(n).replace(/^-0\.0+$/,m=>m.slice(1)).replace("-","−");
const signed=(x,n=3)=>(x>0?"+":"")+fixed(x,n);
const pc=(x,n=2)=>fixed(x*100,n)+"%";
const color=x=>x>0?good:x<0?bad:"#62737a";
const fmt=(x,y,n=3)=>fixed(x,n)+" to "+fixed(y,n);
const ci=z=>pc(z[0],1)+" to "+pc(z[2],1);
const to=(id,val)=>{$(id).textContent=val};
const html=(id,val)=>{$(id).innerHTML=val};
const on=(id,fn,t="click")=>$(id).addEventListener(t,fn);
const press=(id,value)=>$(id).setAttribute("aria-pressed",String(Boolean(value)));
const cell=(k,v,d,cl="")=>`<div><dt>${k}</dt><dd><strong class="${cl}">${v}</strong><span class="note">${d}</span></dd></div>`;
const row=(k,v)=>`<div class="line"><span>${k}</span><b>${v}</b></div>`;
const segment=(x,y,x2,y2,c,w=1)=>`<path d="M${x} ${y} L${x2} ${y2}" stroke="${c}" stroke-width="${w}" stroke-linecap="round"/>`;
const label=(x,y,v,align="start")=>`<text x="${x}" y="${y}" text-anchor="${align}">${v}</text>`;
const dot=(x,y,r,c,title="")=>`<circle cx="${x}" cy="${y}" r="${r}" fill="${c}">${title?`<title>${title}</title>`:""}</circle>`;
const box=(x,y,w,h,c)=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${c}"/>`;
const chunks=(n,fn)=>Array.from({length:n},(_,i)=>fn(i)).join("");
const group=()=>db.blocks[p.cohort];
const records=()=>group().events;
const config=()=>group().config[p.band];
const current=()=>records()[p.index];
const why=r=>r.state==="ok"?r.reason||"Unavailable comparison":r.state;
const cmp=()=>p.who===1?"matched network without offsets":(config().winner==="classical_pair"?"conventional pair":"fluence-scaled fit");
const advantage=x=>x.loss[p.who]-x.loss[0];
function selectTab(name){
 p.tab=name;
 for(const id of ["signals","rank","lab"]){$(id).hidden=id!==name;press("tab-"+id,id===name)}
 if(name==="lab")lab();
 if(name==="rank")rank();
 if(name==="signals")signals();
}
function diagram(){
 let s="";
 for(let i=0;i<7;i++){
  const y=13+i*18;
  s+=segment(2,y,328,y,"#3e5561");
  for(let j=0;j<12;j++){
   const x=j*30+4*(i-3),v=Math.exp(-((x-150)**2)/850)+.48*Math.exp(-((x-202)**2)/600);
   s+=`<rect x="${x}" y="${y-5}" width="27" height="10" rx="1.5" fill="#adffe3" opacity="${Math.min(.99,.1+v)}"/>`;
  }
 }
 html("sample-mark",s+segment(164,1,164,132,"#fff",.8));
}
function signals(){
 const a=config(),all=records(),valid=all.filter(r=>r[p.band]),selected=valid.map(r=>r[p.band]);
 const wins=selected.filter(v=>advantage(v)>0).length;
 const gain=p.who===1?a.effect:a.other;
 const interval=p.who===1?a.range:a.interval;
 const first=p.cohort==="trial";
 press("first",first);press("last",!first);
 $("band").value=p.band;$("rival").value=p.who===1?"blind":"other";
 to("context",first?"The first 60 test bursts came after a 35-burst development set. Each eligible burst receives the same weight.":"These 32 bursts came later. The same timing and reconstruction tests provide a secondary check on the earlier result.");
 html("signals-stats",cell("Eligible bursts",a.n+" / "+all.length,(all.length-a.n)+" outside this comparison")+
 cell("Mean loss reduction",(gain>0?"+":"")+pc(gain),`95% range ${ci(interval)}`,gain>0?"good":"bad")+
 cell("Lower error on",wins+" / "+a.n,"Against the "+cmp())+
 cell("Alignment vs shuffle",signed(a.contrast),"95% range "+fmt(a.noise[0],a.noise[2],2)));
 to("sample-count",p.band==="apart"?"Guarded split":"Whole band");
 html("focus",all.map((r,i)=>`<option value="${i}">${r.name}</option>`).join(""));
 html("cells",all.map((r,i)=>{
  const x=r[p.band],delta=x?advantage(x):0;
  const desc=x?signed(delta):why(r);
  const c=x?color(delta):"#526871";
  const bg=x?(delta>0?"#d1e8e2":"#f6dfd3"):"#e6e9e9";
  return `<button type="button" aria-pressed="false" class="tile" data-index="${i}" style="color:${c};background:${bg}" title="${r.name} · ${desc}" aria-label="${r.name} ${desc}">${String(i+1).padStart(2,"0")}<br>${x?(delta>0?"+":delta<0?"−":"="):"×"}</button>`;
 }).join(""));
 const head=["Record","Timed loss","Rival loss","Difference","Agreement","Shuffle","Status"];
 html("results",`<table><thead><tr>${head.map(k=>`<th scope="col">${k}</th>`).join("")}</tr></thead><tbody>`+
 all.map((r,i)=>{
  const x=r[p.band];
  return `<tr><td><button data-index="${i}">${r.name}</button></td>`+(x?[x.loss[0],x.loss[p.who],advantage(x),x.true,x.null].map(v=>`<td>${fixed(v,4)}</td>`).join("")+"<td>Eligible</td>":`<td colspan="5">—</td><td>${why(r)}</td>`)+"</tr>";
 }).join("")+"</tbody></table>");
 const note=first?
 ["Timing helped. Neural superiority remains open.","In the guarded comparison the timed network reduced mean loss by 10.49% against its matched control. It lost to the strongest conventional method by 1.98%. On the full band it led that conventional method by 5.23%, with an interval spanning zero."]:
 ["The later evidence was weaker.","The guarded gain over the matched network fell to 6.94%. The difference in upper-frequency agreement against shuffling was 0.041 with an interval spanning zero. Conventional reconstruction had lower mean loss on both frequency comparisons. Too few eligible events remained to repeat the original decision test."];
 html("verdict",`<h3>${note[0]}</h3><p>${note[1]}</p>`);
 focusAt(p.index);
}
function focusAt(i){
 const a=records();
 p.index=(i+a.length)%a.length;
 const r=current(),x=r[p.band];$("focus").value=String(p.index);
 $("cells").querySelectorAll("[data-index]").forEach(b=>b.setAttribute("aria-pressed",String(Number(b.dataset.index)===p.index)));
 to("event-no",`${p.index+1} / ${a.length}`);
 to("focusTitle",r.name.slice(3,7)+" · "+r.name.slice(7,9)+"/"+r.name.slice(9,11));
 $("error-panel").hidden=!x;
 if(!x){
  to("reading","Excluded from this comparison. The recorded reason was “"+why(r)+"”.");html("eventlines","");html("residual","");
 }else{
  const delta=advantage(x);
  to("reading",`The timed network had ${delta===0?"the same error as":fixed(Math.abs(delta),4)+(delta>0?" less":" more")+" normalized error than"} the ${cmp()}.`);
  html("eventlines",row("Timed loss",fixed(x.loss[0],4))+row("Comparator loss",fixed(x.loss[p.who],4))+row("Reference signal / noise",fixed(x.signal,1))+row("Agreement / shuffled",fixed(x.true)+" / "+fixed(x.null)));
  const u=x.profiles[0],v=x.profiles[p.who],h=106/Math.max(1e-8,...u,...v);
  let s=segment(10,125,395,125,"#8da29f");
  for(let j=0;j<32;j++){
   const px=10+j*12;
   s+=box(px,125-u[j]*h,5,u[j]*h,good)+box(px+5,125-v[j]*h,5,v[j]*h,"#c56935");
  }
  s+=segment(202,9,202,126,"#748789",.8)+label(10,149,"−16 ticks")+label(202,149,"0","middle")+label(395,149,"+16","end");
  html("residual",s);
 }
 const series=a.map(e=>e[p.band]).filter(Boolean);
 const vals=series.map(advantage),rng=Math.max(.001,...vals.map(Math.abs));
 const stack={},cx=270;
 let svg=segment(24,128,516,128,"#97ada8")+segment(cx,8,cx,132,"#97ada8");
 const bins=vals.map(v=>Math.round(20*v/rng));
 bins.forEach(k=>stack[k]=(stack[k]||0)+1);
 const max=Math.max(...Object.values(stack)),dy=Math.min(11,110/max),radius=Math.min(4.5,dy*.43);
 for(const [j,z]of series.entries()){
  const b=bins[j]; const x0=cx+b*12,y=124-(--stack[b])*dy;
  if(z===x)svg+=`<circle cx="${x0}" cy="${y}" r="8" fill="none" stroke="#132d3a" stroke-width="1.6"/>`;
  svg+=dot(x0,y,radius,color(vals[j]),signed(vals[j],4));
 }
 svg+=label(22,150,"−"+fixed(rng,2))+label(270,150,"0","middle")+label(518,150,"+"+fixed(rng,2),"end")+label(22,170,"Comparator wins")+label(518,170,"Timed wins","end");
 html("distribution",svg);to("cloud-note","Each dot is comparator loss minus timed loss, grouped into equal bins."+(x?" The ring marks the selected burst.":""));
}

function rank(){
 const a=db.ranks[p.ranking],weighted=p.ranking==="weighted";
 press("weight",weighted);press("basic",!weighted);
 const n=Math.floor(a.names.length/3);
 const items=a.names.map(name=>db.blocks.later.events.find(r=>r.name===name).apart.true);
 html("rank-stats",cell("Rank correlation",fixed(a.rho),"25 eligible outcomes")+cell("First eight",fixed(a.mean),"Mean agreement")+cell("Remaining 17",fixed(a.rest),"Mean agreement")+cell("Difference",signed(a.mean-a.rest),"95% range "+fmt(a.range[0],a.range[2],2)));
 const y=t=>147-128*t, x=i=>50+i*19.4;
 const clr=i=>i<n?good:"#768d93";
 let plot=box(40,18,x(n)-50,258,"#dbece8");
 for(const v of [-1,-.5,0,.5,1])plot+=segment(39,y(v),524,y(v),v?"#c3d0cc":"#728984")+label(32,y(v)+5,fixed(v,1),"end");
 plot+=segment(x(0)-7,y(a.mean),x(n-1)+7,y(a.mean),good,2)+segment(x(n)-7,y(a.rest),x(24)+7,y(a.rest),"#516c76",2);
 plot+=items.map((v,i)=>dot(x(i),y(v),i===p.rankIndex?8:4.7,clr(i),a.names[i]+" · "+fixed(v))+(i===p.rankIndex?`<circle cx="${x(i)}" cy="${y(v)}" r="10.5" stroke="#132d3a" stroke-width="1.5" fill="none"/>`:"")).join("");
 plot+=label(40,301,"Rank 1")+label(x(7),301,"8","middle")+label(519,301,"25","end");
 html("rankPlot",plot);
 html("rankboxes",a.names.map((name,i)=>`<button data-order="${i}" style="color:${clr(i)};background:${i<8?"#cde9e2":"#eaefef"}" aria-pressed="${i===p.rankIndex}" title="${name}" aria-label="Select rank ${i+1}, ${name}">${i+1}</button>`).join(""));
 html("shortlist",a.names.slice(0,n).map((name,i)=>`<div class="line"><button data-order="${i}" aria-pressed="${i===p.rankIndex}">${name}</button><b>${fixed(items[i])}</b></div>`).join(""));
 to("inspect",`Inspect ${a.names[p.rankIndex]} →`);
 const shared=db.ranks.weighted.names.slice(0,8).filter(v=>db.ranks.broad_snr.names.slice(0,8).includes(v)).length;
 to("compareLists",`${shared} of these eight are shared by both lists. The selected event ranks ${p.rankIndex+1} and has agreement ${fixed(items[p.rankIndex])}.`);
}
function simulate(separation,phase,sigma,count){
 const wave=t=>Math.exp(-.5*((t+separation*.5)/sigma)**2)+.78*Math.exp(-.5*((t-separation*.5)/sigma)**2);
 const avg=t=>{
  let q=0;
  for(let i=0;i<128;i++)q+=wave(t+tick*((i+.5)/128-.5));
  return q/128;
 };
 const samples=n=>Array.from({length:10*n+1},(_,i)=>{const a=tick*(i/n-5+phase);return [a,avg(a)]});
 const peaks=r=>r.filter((v,i)=>i>0&&i<r.length-1&&v[1]>.005&&v[1]>r[i-1][1]&&v[1]>r[i+1][1]).length;
 const flat=samples(1),interleaved=samples(count);
 return {wave,flat,interleaved,one:peaks(flat),many:peaks(interleaved)};
}
function lab(){
 const vals=["sep","phase","width","offsets"].map(id=>Number($(id).value));
 const [gap,ph,w,n]=vals;
 const f=simulate(gap,ph,w,n);
 to("sepVal",fixed(gap,2)+" ms");to("phaseVal",signed(ph,2)+" ticks");to("widthVal",fixed(w,2)+" ms");to("offsetsVal",String(n));
 const left=41,right=656,bottom=292;
 const xy=t=>left+(right-left)*(t+3)/6;
 const y=v=>bottom-v*147;
 let g=`<defs><clipPath id="lab-clip"><rect x="${left}" y="7" width="${right-left}" height="292"/></clipPath></defs>`;
 for(const q of [0,.5,1,1.5])g+=segment(left,y(q),right,y(q),"#d5ddd9")+label(32,y(q)+5,fixed(q,1),"end");
 for(let i=-3;i<=3;i++)g+=label(xy(i),316,String(i),"middle");
 g+=label((left+right)/2,340,"Time (ms)","middle")+'<g clip-path="url(#lab-clip)">';
 g+=`<path fill="none" stroke="#85919a" stroke-width="2.1" d="${chunks(601,i=>{let t=-3+.01*i;return (i?" L":"M")+xy(t)+" "+y(f.wave(t))})}"/>`;
 for(const [t,h]of f.flat){
  g+=box(xy(t-tick/2),y(h),xy(tick)-xy(0),bottom-y(h),"#c95f2820")+segment(xy(t-tick/2),y(h),xy(t+tick/2),y(h),"#b8521e",3)+segment(xy(t-tick/2),bottom,xy(t-tick/2),y(h),"#b8521e",1);
 }
 for(const [t,h]of f.interleaved)g+=dot(xy(t),y(h),n>6?2.7:3.6,good,`${fixed(t,2)} ms · ${fixed(h,3)}`);
 html("labPlot",g+"</g>");
 html("maxima",row("Peaks on one clock",f.one)+row("Peaks after staggering",f.many)+row("Time between points",fixed(1000*tick/n,1)+" µs"));
 return f;
}
function csv(){
 const header="event,cohort,comparison,baseline,status,timed_loss,rival_loss,difference,agreement,shuffled,signal_noise";
 const lines=records().map(r=>{
  const z=r[p.band],base=[r.name,p.cohort,p.band,p.who===1?"blind":config().winner,z?"eligible":why(r)];
  return base.concat(z?[z.loss[0],z.loss[p.who],advantage(z),z.true,z.null,z.signal]:["","","","","",""]).join(",");
 });
 const u=URL.createObjectURL(new Blob([[header,...lines].join("\r\n")+"\r\n"],{type:"text/csv;charset=utf-8"}));
 const a=document.createElement("a");a.href=u;a.download=`EchoBounds-${p.cohort}-${p.band}-${p.who}.csv`;a.click();setTimeout(()=>URL.revokeObjectURL(u),500);return lines;
}
for(const v of ["signals","rank","lab"])on("tab-"+v,()=>selectTab(v));
for(const [id,key]of [["first","trial"],["last","later"]])on(id,()=>{p.cohort=key;p.index=records().findIndex(r=>r[p.band]);signals()});
for(const id of ["band","rival"])on(id,()=>{p.band=$("band").value;p.who=$("rival").value==="blind"?1:2;signals()},"change");
for(const id of ["cells","results"])on(id,e=>{const el=e.target.closest("[data-index]");if(el){focusAt(+el.dataset.index);if(id==="results")$("focus").focus()}});
on("focus",()=>focusAt(+$("focus").value),"change");on("next",()=>focusAt(p.index+1));on("prev",()=>focusAt(p.index-1));on("csv",csv);
for(const [id,key]of [["weight","weighted"],["basic","broad_snr"]])on(id,()=>{p.ranking=key;p.rankIndex=0;rank()});
for(const id of ["rankboxes","shortlist"])on(id,e=>{const el=e.target.closest("[data-order]");if(el){p.rankIndex=+el.dataset.order;rank();$(id).querySelector('[aria-pressed="true"]')?.focus({preventScroll:true})}});
on("inspect",()=>{const name=db.ranks[p.ranking].names[p.rankIndex];p.cohort="later";p.band="apart";p.index=records().findIndex(r=>r.name===name);selectTab("signals");$("focus").focus()});
for(const id of ["sep","phase","width","offsets"])on(id,lab,"input");
on("reset",()=>{for(const id of ["sep","phase","width","offsets"])$(id).value=$(id).defaultValue;lab()});
diagram();selectTab("signals");
