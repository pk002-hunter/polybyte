"use strict";
const {groups,splits}=SAVINGS;
const $=id=>document.getElementById(id);
const sizes=Object.keys(splits.opus.totals);
const names={en:"English",hi:"Hindi",ar:"Arabic",zh:"Chinese",es:"Spanish",ja:"Japanese",ta:"Tamil",te:"Telugu",bn:"Bengali",mr:"Marathi"};
const models={
  iterated:"Iterated · Exp 07",
  balanced:"Balanced · Exp 07",
  langnorm:"Lang-norm · Exp 07",
  savings:"Savings · Exp 06",
  frequency:"Frequency · Exp 05"
};
const eyebrows={
  iterated:"Experiment 07 &nbsp; / &nbsp; Iterative GPU deletion-cost pruning",
  balanced:"Experiment 07 &nbsp; / &nbsp; Language-balanced iterative GPU pruning",
  langnorm:"Experiment 07 &nbsp; / &nbsp; Language-normalized GPU deletion-cost pruning",
  savings:"Experiment 06 &nbsp; / &nbsp; One-shot GPU deletion-cost pruning",
  frequency:"Experiment 05 &nbsp; / &nbsp; Cross-word learning + CUDA pruning"
};
const exp07=new Set(["iterated","balanced","langnorm"]);

if(typeof BALANCED!=="undefined"){
  for(const variant of BALANCED.variants){
    for(const splitKey of ["opus","fresh"]){
      const src=BALANCED.totals[variant][splitKey];
      const dst=splits[splitKey].totals;
      for(const s of sizes){
        for(const [ds,langs] of Object.entries(src[s])){
          for(const [k,row] of Object.entries(langs)){
            dst[s][ds][k][variant]=row[variant];
          }
        }
      }
      splits[splitKey].ci[variant]=BALANCED.ci[variant][splitKey];
    }
  }
}

const allRefs=Object.fromEntries([...$("ref").options].map(o=>[o.value,o.text]));
const mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
const fmt=n=>n.toLocaleString("en-US");
const pct=x=>(x<0?"−":"+")+Math.abs(x).toFixed(2)+"%";
const delta=(row,cand,ref)=>100*(1-row[cand]/row[ref]);

let size="65536",group="Original six";

function controls(id,entries,action){
  for(const [key,label] of entries){
    const b=document.createElement("button");
    b.textContent=label;
    b.dataset.key=key;
    b.onclick=()=>{action(key);render()};
    $(id).append(b);
  }
}
controls("groups",Object.keys(groups).map(k=>[k,k]),key=>{
  if(group!==key&&$("ref").value!=="frequency"&&$("ref").value!=="savings"){
    $("ref").value=key==="Indic"?"marked":"bpe";
  }
  group=key;
});
controls("sizes",sizes.map(s=>[s,fmt(+s)]),key=>size=key);

$("model").value="iterated";
$("ref").value="bpe";
$("model").onchange=$("ref").onchange=$("split").onchange=render;

function syncOptions(){
  const model=$("model").value;
  for(const opt of $("ref").options){
    const same=opt.value===model;
    opt.hidden=same;
    opt.disabled=same;
  }
  if($("ref").value===model)$("ref").value=model==="savings"?"frequency":"savings";

  const repeatOpt=[...$("split").options].find(o=>o.value==="repeat");
  if(repeatOpt){
    const is07=exp07.has(model);
    repeatOpt.hidden=is07;
    repeatOpt.disabled=is07;
    if(is07&&$("split").value==="repeat")$("split").value="opus";
  }
}

function chart(values){
  const min=Math.min(0,...values),max=Math.max(15,...values);
  const span=max-min||1;
  const y=v=>134-98*(v-min)/span;
  const x=i=>11+i*26;
  const pts=values.map((v,i)=>x(i)+","+y(v)).join(" ");
  const dots=values.map((v,i)=>'<span class="point '+(sizes[i]===size?"chosen":"")+'" style="left:'+x(i)+'%;top:'+(y(v)-17)+'px">'+pct(v)+'</span><span class="tick '+(sizes[i]===size?"chosen":"")+'" style="left:'+x(i)+'%">'+(+sizes[i]/1024)+'K</span><i class="dot '+(sizes[i]===size?"active":"")+'" style="left:'+x(i)+'%;top:'+y(v)+'px"></i>').join("");
  $("plot").innerHTML=`<svg aria-hidden="true" viewBox="0 0 100 176" preserveAspectRatio="none">
    <defs><linearGradient id="shade" x2="0" y2="1"><stop stop-color="#69e6c6" stop-opacity=".26"/><stop offset="1" stop-color="#69e6c6" stop-opacity=".02"/></linearGradient></defs>
    <path d="M2 ${y(0)} H98" stroke="#536377" vector-effect="non-scaling-stroke"/>
    <path d="M2 ${y(15)} H98" stroke="#ffcf83" stroke-dasharray="5 4" vector-effect="non-scaling-stroke"/>
    <polygon points="11,134 ${pts} 89,134" fill="url(#shade)"/>
    <polyline points="${pts}" fill="none" stroke="#73efd0" stroke-width="2.5" vector-effect="non-scaling-stroke"/></svg>`+dots;
}

function render(){
  syncOptions();
  const model=$("model").value,splitKey=$("split").value,ref=$("ref").value;
  const split=splits[splitKey],data=split.totals,matrix=data[size];
  const keys=groups[group],datasets=split.datasets;
  const languages=(s,r,g=keys)=>g.map(k=>mean(Object.values(data[s]).map(ds=>delta(ds[k],model,r))));
  const score=(r,s=size,g=keys)=>mean(languages(s,r,g));

  for(const b of document.querySelectorAll(".switch button")){
    b.setAttribute("aria-pressed",[group,size].includes(b.dataset.key));
  }
  $("eyebrow").innerHTML=eyebrows[model];

  const result=score(ref);
  const ciMap=split.ci&&split.ci[model]?split.ci[model][size][group]:null;
  const limits=ciMap?ciMap[ref]:null;
  const modelName=models[model].split(" · ")[0];
  $("title").textContent=modelName+" vs "+allRefs[ref];
  $("value").textContent=pct(result);
  $("value").classList.toggle("loss",result<0);
  $("interval").textContent=limits?"95% interval  "+limits.map(v=>pct(v)).join(" to "):"Earlier evaluation · rescored";
  if(ref==="frequency"||ref==="savings"){
    $("gap").textContent=result===0?"Identical token counts":"Direct pruning delta · "+pct(result)+" ("+(result<0?"more":"fewer")+" tokens with "+modelName.toLowerCase()+")";
  }else{
    $("gap").textContent=Math.abs(result-15).toFixed(2)+" percentage points "+(result>=15?"above":"below")+" 15%";
  }
  chart(sizes.map(s=>score(ref,s)));
  $("selected").textContent=fmt(+size)+" IDs";

  const changes=languages(size,ref);
  const lo=Math.min(0,...changes),hi=Math.max(0,...changes);
  const scale=100/(hi-lo||1);
  $("bars").innerHTML=changes.map((v,i)=>`<div class="lang ${v<0?"down":""}">${names[keys[i]]}<div class="track" style="--zero:${-lo*scale}%"><i style="left:${(Math.min(v,0)-lo)*scale}%;width:${Math.abs(v)*scale}%"></i></div><strong>${pct(v)}</strong></div>`).join("");

  $("rule").textContent="Both 15% group targets at "+fmt(+size)+" IDs ("+split.label+").";
  const targetRows=[
    ["Original six · Byte BPE",score("bpe",size,groups["Original six"]),group==="Original six"],
    ["Original six · Byte WordPiece",score("wordpiece",size,groups["Original six"]),group==="Original six"],
    ["Indic · Unicode-aware BPE",score("marked",size,groups["Indic"]),group==="Indic"]
  ];
  $("checks").innerHTML=targetRows.map(([label,val,active])=>`<div class="test ${active?"active-group":""}"><span>${label}</span><strong>${pct(val)}</strong><em class="${val>=15?"met":""}">${val>=15?"Met":"Missed"}</em></div>`).join("");

  const pairRef=model==="frequency"?"savings":"frequency";
  const pairVal=mean(keys.map(k=>mean(Object.values(matrix).map(ds=>delta(ds[k],model,pairRef)))));
  const pairCi=split.ci&&split.ci[model]?split.ci[model][size][group][pairRef]:null;
  $("pair").textContent=modelName+" vs "+pairRef+" on identical "+group+" samples ("+fmt(+size)+" IDs): "+pct(pairVal)+(pairCi?" ["+pairCi.map(v=>pct(v)).join(", ")+"]":"")+" · "+(pairVal<0?modelName.toLowerCase()+" used "+Math.abs(pairVal).toFixed(2)+"% more tokens":modelName.toLowerCase()+" used "+pairVal.toFixed(2)+"% fewer tokens")+".";

  const bestVal=Math.max(...changes),bestLang=names[keys[changes.indexOf(bestVal)]];
  $("insight").textContent=bestVal<=0?"All languages in "+group+" used at least as many tokens as "+allRefs[ref]+".":bestLang+" had the largest saving against "+allRefs[ref]+" ("+pct(bestVal)+"). "+changes.filter(v=>v>0).length+" of "+keys.length+" languages used fewer tokens.";

  const entries=Object.entries(matrix).flatMap(([ds,g])=>keys.map(k=>[datasets[ds],names[k],g[k].rows,g[k][ref],g[k][model],delta(g[k],model,ref)]));
  $("scope").textContent=fmt(entries.reduce((a,r)=>a+r[2],0))+" examples · "+allRefs[ref]+" compared with "+modelName.toLowerCase()+" pruning.";
  const heads=["Language","Examples",allRefs[ref],modelName,"Saved"];
  $("table").innerHTML=Object.keys(matrix).map(ds=>`<table><caption>${datasets[ds]}</caption><thead><tr>${heads.map(h=>"<th scope='col'>"+h+"</th>").join("")}</tr></thead><tbody>${entries.filter(r=>r[0]===datasets[ds]).map(r=>"<tr><td>"+r[1]+"</td>"+r.slice(2,5).map(n=>"<td>"+fmt(n)+"</td>").join("")+"<td>"+pct(r[5])+"</td></tr>").join("")}</tbody></table>`).join("");

  $("save").onclick=()=>{
    const rows=[["Model","Split","Group","IDs","Reference","Dataset","Language","Examples","Reference tokens","Candidate tokens","Reduction percent"],...entries.map(r=>[model,splitKey,group,size,allRefs[ref],...r.slice(0,5),(r[5]<0?"-":"+")+Math.abs(r[5]).toFixed(4)])];
    const url=URL.createObjectURL(new Blob([rows.map(r=>r.join(",")).join("\r\n")],{type:"text/csv"}));
    const a=document.createElement("a");
    a.href=url;a.download="polybyte-"+model+"-"+splitKey+"-"+group+"-"+ref+"-"+size+".csv";a.click();
    setTimeout(()=>URL.revokeObjectURL(url),1000);
  };
}
render();
