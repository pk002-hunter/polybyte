"use strict";
const {totals,groups,ci}=BENCHMARK;
const $=id=>document.getElementById(id);
const sizes=Object.keys(totals.fresh);
const names={en:"English",hi:"Hindi",ar:"Arabic",zh:"Chinese",es:"Spanish",ja:"Japanese",ta:"Tamil",te:"Telugu",bn:"Bengali",mr:"Marathi"};
const refs=Object.fromEntries([...$("ref").options].map(o=>[o.value,o.text]));
const datasets={flores:"FLORES",xlsum:"XL-Sum",ntrex:"NTREX"};
const mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
const fmt=n=>n.toLocaleString("en-US");
const pct=x=>(x<0?"−":"+")+Math.abs(x).toFixed(2)+"%";
const delta=(row,ref)=>100*(1-row.hybrid/row[ref]);
let size="65536",group="Original six";
function controls(id,keys,action){
  for(const key of keys){
    const b=document.createElement("button");
    b.textContent=id==="sizes"?fmt(+key):key;
    b.dataset.key=key;
    b.onclick=()=>{action(key);render()};
    $(id).append(b);
  }
}
controls("groups",Object.keys(groups),key=>{
  if(group!==key)$("ref").value=key==="Indic"?"marked":"bpe";
  group=key;
});
controls("sizes",sizes,key=>size=key);
$("ref").onchange=$("split").onchange=render;
function chart(values){
  const min=Math.min(0,...values),max=Math.max(15,...values);
  const y=v=>145-110*(v-min)/(max-min);
  const x=i=>11+i*26;
  const pts=values.map((v,i)=>x(i)+","+y(v)).join(" ");
  const dots=values.map((v,i)=>'<span class="point '+(sizes[i]===size?"chosen":"")+'" style="left:'+x(i)+'%;top:'+(y(v)-17)+'px">'+pct(v)+'</span><span class="tick '+(sizes[i]===size?"chosen":"")+'" style="left:'+x(i)+'%">'+(+sizes[i]/1024)+'K</span><i class="dot '+(sizes[i]===size?"active":"")+'" style="left:'+x(i)+'%;top:'+y(v)+'px"></i>').join("");
  $("plot").innerHTML=`<svg aria-hidden="true" viewBox="0 0 100 176" preserveAspectRatio="none">
    <defs><linearGradient id="shade" x2="0" y2="1"><stop stop-color="#69e6c6" stop-opacity=".26"/><stop offset="1" stop-color="#69e6c6" stop-opacity=".02"/></linearGradient></defs>
    <path d="M2 ${y(0)} H98" stroke="#536377" vector-effect="non-scaling-stroke"/>
    <path d="M2 ${y(15)} H98" stroke="#ffcf83" stroke-dasharray="5 4" vector-effect="non-scaling-stroke"/>
    <polygon points="11,145 ${pts} 89,145" fill="url(#shade)"/>
    <polyline points="${pts}" fill="none" stroke="#73efd0" stroke-width="2.5" vector-effect="non-scaling-stroke"/></svg>`+dots;
}
function render(){
  const split=$("split").value,ref=$("ref").value;
  const keys=groups[group],data=totals[split],matrix=data[size];
  const languages=(s,r)=>keys.map(k=>mean(Object.values(data[s]).map(ds=>delta(ds[k],r))));
  const score=(r,s=size)=>mean(languages(s,r));
  for(const b of document.querySelectorAll(".switch button"))b.setAttribute("aria-pressed",[group,size].includes(b.dataset.key));
  const result=score(ref),limits=ci[size][group][ref];
  $("title").textContent="Token reduction vs "+refs[ref];
  $("value").textContent=pct(result);
  $("value").classList.toggle("loss",result<0);
  $("interval").textContent=split==="fresh"?"95% interval  "+limits.map(v=>v.toFixed(2)+"%").join(" to "):"Earlier evaluation · rescored";
  $("gap").textContent=Math.abs(result-15).toFixed(2)+" percentage points "+(result>=15?"above":"below")+" 15%";
  chart(sizes.map(s=>score(ref,s)));
  $("selected").textContent=fmt(+size)+" IDs";
  const changes=languages(size,ref);
  const lo=Math.min(0,...changes),hi=Math.max(0,...changes);
  const scale=100/(hi-lo||1);
  $("bars").innerHTML=changes.map((v,i)=>`<div class="lang ${v<0?"down":""}">${names[keys[i]]}<div class="track" style="--zero:${-lo*scale}%"><i style="left:${(Math.min(v,0)-lo)*scale}%;width:${Math.abs(v)*scale}%"></i></div><strong>${pct(v)}</strong></div>`).join("");
  const primary=group==="Indic"?["marked"]:["bpe","wordpiece"];
  $("rule").textContent=group==="Indic"?"Save 15% against Unicode-aware BPE.":"Save 15% against both byte baselines at this size.";
  $("checks").innerHTML=primary.map(r=>`<div class="test">${refs[r]}<strong>${pct(score(r))}</strong><span class="${score(r)>=15?"met":""}">${score(r)>=15?"Met":"Missed"}</span></div>`).join("");
  const best=keys[changes.indexOf(Math.max(...changes))];
  $("insight").textContent=Math.max(...changes)<=0?"All languages used at least as many tokens as "+refs[ref]+".":names[best]+" had the largest saving against "+refs[ref]+" ("+pct(Math.max(...changes))+"). "+changes.filter(v=>v>0).length+" of "+keys.length+" languages used fewer tokens.";
  const entries=Object.entries(matrix).flatMap(([ds,g])=>keys.map(k=>[datasets[ds],names[k],g[k].rows,g[k][ref],g[k].hybrid,delta(g[k],ref)]));
  $("scope").textContent=fmt(entries.reduce((a,r)=>a+r[2],0))+" examples · "+refs[ref]+" compared with the hybrid model.";
  const heads=["Language","Examples","Reference","Hybrid","Saved"];
  $("table").innerHTML=Object.keys(matrix).map(ds=>`<table><caption>${datasets[ds]}</caption><thead><tr>${heads.map(h=>"<th scope='col'>"+h+"</th>").join("")}</tr></thead><tbody>${entries.filter(r=>r[0]===datasets[ds]).map(r=>"<tr><td>"+r[1]+"</td>"+r.slice(2,5).map(n=>"<td>"+fmt(n)+"</td>").join("")+"<td>"+pct(r[5])+"</td></tr>").join("")}</tbody></table>`).join("");
  $("save").onclick=()=>{
    const rows=[["Split","Group","IDs","Reference","Dataset","Language","Examples","Reference tokens","Hybrid tokens","Reduction percent"],...entries.map(r=>[split,group,size,refs[ref],...r])];
    const url=URL.createObjectURL(new Blob([rows.map(r=>r.join(",")).join("\r\n")],{type:"text/csv"}));
    const a=document.createElement("a");
    a.href=url;a.download="polybyte-"+split+"-"+group+"-"+ref+"-"+size+".csv";a.click();
    setTimeout(()=>URL.revokeObjectURL(url),1000);
  };
}
render();
