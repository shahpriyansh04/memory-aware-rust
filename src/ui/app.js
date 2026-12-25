"use strict";
const $=id=>document.getElementById(id);
const set=(el,value)=>{if(el.textContent!==value)el.textContent=value};
const bytes=n=>n==null?"unknown":(n/1048576).toLocaleString(undefined,{maximumFractionDigits:1})+" MiB";
const auth=key=>({Authorization:"Bearer "+key});
let key="", timer, revision=0, paused=false, delay=2000, age=null, failed=false, reasons={}, polling=false;
let generation=null, preview=null, busy=false, edit=0;
function forget(){
  edit++;preview=null;$("apply").disabled=true;
  set($("estimate"),"Preview a change before applying it.");
}
function refresh(){
  clearTimeout(timer);
  if(!paused&&!polling)poll();
}
function updateControls(){
  const locked=busy||!key||failed||age===null||performance.now()-age>=6000;
  for(const el of document.querySelectorAll("[data-action],#preview,#apply")){
    el.disabled=locked||(el.id==="apply"&&!preview)||!!el.closest(".retired");
  }
}
async function change(path,method,body,headers={},onSuccess){
  if(busy||!key||failed||age===null||performance.now()-age>=6000)return;
  const rev=revision;
  busy=true;updateControls();set($("notice"),"Checking change…");
  try{
    const res=await fetch(path,{method,cache:"no-store",signal:AbortSignal.timeout(8000),
      headers:{...auth(key),...headers,...(body?{"Content-Type":"application/json"}:{})},
      body:body?JSON.stringify(body):undefined});
    const info=await res.json().catch(()=>({}));
    if(rev!==revision)return;
    if(!res.ok){
      if(res.status===409)forget();
      const blockers=info.details?.blockers||info.blockers||[];
      set($("notice"),[info.error?.message||"Change refused.",res.status===409?"Review the updated report before retrying.":"",
        blockers.length?"Blocking requests "+blockers.join(", "):""].filter(Boolean).join(" "));
      return;
    }
    set($("notice"),info.message||"Change accepted.");
    onSuccess?.(info);
  }catch{if(rev===revision)set($("notice"),"Could not confirm the change. Check the report before retrying.")}
  finally{busy=false;updateControls();refresh()}
}
function action(label){
  const btn=document.createElement("button");
  btn.type="button";btn.dataset.action="";set(btn,label);return btn;
}
function rowActions(el,id,item){
  if(id==="groups"&&item.version!=null){
    let button=el.querySelector("button");
    if(!button){button=action("");el.append(button)}
    const op=item.paused?"resume":"pause";
    set(button,item.paused?"Resume":"Pause");
    button.setAttribute("aria-label",button.textContent+" group "+item.id);
    button.onclick=()=>change("/api/groups/"+encodeURIComponent(item.id)+"/"+op,"POST",null,
      {"If-Match":'"'+item.version+'"'});
  }
  if(id==="queue"){
    let select=el.querySelector("select");
    if(!select){
      select=document.createElement("select");
      select.setAttribute("aria-label","Class of "+item.id);
      for(const name of ["interactive","normal","background"])select.add(new Option(name,name));
      select.onchange=()=>select.dataset.changed="yes";
      const apply=action("Change class");
      apply.setAttribute("aria-label","Change class of "+item.id);
      apply.onclick=()=>change("/api/requests/"+encodeURIComponent(item.id),"PATCH",
        {service_class:select.value},{},()=>delete select.dataset.changed);
      el.append(select,apply);
    }
    if(!select.dataset.changed)select.value=item.service_class;
  }
}
function budgetFields(s){
  if(generation!==s.generation){generation=s.generation;forget()}
  const pools=s.pools.filter(p=>p.kind!=="cells"&&p.budget!=null);
  $("settings").hidden=!pools.length||generation==null;
  const fields=$("amounts");
  const names=JSON.stringify(pools.map(p=>p.id));
  if(fields.dataset.names!==names){
    fields.replaceChildren();fields.dataset.names=names;forget();
    for(const p of pools){
      const label=document.createElement("label");
      const input=document.createElement("input");
      input.type="number";input.required=true;input.min="1";input.step="1";
      input.dataset.pool=p.id;
      input.oninput=()=>{input.dataset.changed="yes";forget()};
      label.append(p.id+" in MiB",input);fields.append(label);
    }
  }
  [...fields.querySelectorAll("input")].forEach((input,i)=>{
    if(!input.dataset.changed)input.value=Math.floor(pools[i].budget/1048576);
  });
}
$("budget").onsubmit=e=>{
  e.preventDefault();forget();
  const budget_mib=Object.fromEntries([...$("amounts").querySelectorAll("[data-changed]")].map(i=>[i.dataset.pool,i.valueAsNumber]));
  if(!Object.keys(budget_mib).length){set($("estimate"),"Edit a budget first.");return}
  const current={generation,budget_mib},when=edit;
  change("/api/settings","PUT",{mode:"preview",...current},{},info=>{
    if(when!==edit)return;
    preview=current;
    const peaks=Object.entries(info.projected_mib||{}).map(([name,n])=>name+" "+n+" MiB");
    set($("estimate"),peaks.length?"Projected peak · "+peaks.join(", "):"Budget accepted for preview.");
  });
};
$("apply").onclick=()=>{
  if(!preview)return;
  const payload=preview;$("preview").focus();forget();
  const when=edit;
  change("/api/settings","PUT",{mode:"apply",...payload},{},()=>{
    if(when===edit)for(const i of $("amounts").querySelectorAll("input"))delete i.dataset.changed;
  });
};
for(const [id,path,ext] of [["metrics","/metrics","txt"],["diagnostics","/api/diagnostics","json"]]){
  $(id).onclick=async()=>{
    const rev=revision;
    try{
      const res=await fetch(path,{headers:auth(key),cache:"no-store",redirect:"error",signal:AbortSignal.timeout(8000)});
      if(!res.ok)throw Error();
      const data=await res.blob();
      if(rev!==revision)return;
      const link=document.createElement("a");
      link.href=URL.createObjectURL(data);link.download="memory-aware-"+id+"."+ext;link.click();
      setTimeout(()=>URL.revokeObjectURL(link.href),10000);
      set($("notice"),"Downloading "+id+".");
    }catch{if(rev===revision)set($("notice"),"Could not download "+id+".")}
  };
}
function freshness(){
  if(!key)return;
  updateControls();
  const stale=failed||age===null||performance.now()-age>=6000;
  document.body.classList.toggle("stale",stale);
  set($("fresh"),(stale?"Stale data. ":"Current report. ")+(paused?"Polling paused.":failed?"Connection lost. Retrying.":""));
}
setInterval(freshness,500);
function render(id,rows,describe){
  const root=$(id);
  const existing=new Map([...root.children].map(el=>[el.dataset.id,el]));
  if(!root.children.length)root.replaceChildren();
  for(const item of rows){
    const k=String(item.id);
    let el=existing.get(k);
    existing.delete(k);
    if(!el){
      el=document.createElement("div");el.className="row";el.dataset.id=k;
      el.append(document.createElement("span"));
      if(id==="active"||id==="queue"){
        const btn=document.createElement("button");btn.type="button";btn.dataset.action="";btn.textContent="Cancel";
        btn.setAttribute("aria-label","Cancel "+k);
        btn.onclick=async()=>{
          if(!confirm("Cancel "+k+"?"))return;
          try{
            const res=await fetch("/api/requests/"+encodeURIComponent(k),{method:"DELETE",headers:auth(key)});
            if(!res.ok)throw Error();
            set(btn,"Stopping…");
          }catch{set(btn,"Retry cancel")}
        };
        el.append(btn);
      }
      root.append(el);
    }
    el.classList.remove("retired");el.onfocusout=null;
    set(el.firstChild,describe(item));rowActions(el,id,item);
    if(id==="pools"){
      let m=el.querySelector("meter");
      if(!m){
        m=document.createElement("meter");m.setAttribute("aria-label","Measured memory in use for "+k);
        const f=document.createElement("div");f.className="forecast";el.append(m,f);
      }
      m.hidden=item.in_use==null||!item.budget;m.max=item.budget||1;m.value=item.in_use||0;
      set(el.lastChild,"Forecast · Reserved "+bytes(item.reserved)+" · Projected peak "+bytes(item.projected_peak));
    }
  }
  for(const el of existing.values()){
    if(el.contains(document.activeElement)){
      el.classList.add("retired");set(el.firstChild,"No longer in this list.");
      el.onfocusout=()=>el.remove();
    }else el.remove();
  }
  if(!root.children.length)set(root,"None");
}
function draw(s){
  reasons=s.reasons||{};
  const workers=s.workers?.length?s.workers:[s];
  const aliases=workers.map(w=>w.model).filter(Boolean);
  if(!$("model").value&&aliases.length)$("model").value=aliases[0];
  if($("aliases").dataset.names!==JSON.stringify(aliases)){
    $("aliases").replaceChildren(...aliases.map(name=>new Option(name,name)));
    $("aliases").dataset.names=JSON.stringify(aliases);
  }
  $("tools").hidden=false;
  render("worker",workers.map((w,i)=>({...w,id:w.model||i})),w=>[
    w.model,w.state,w.state_reason,"Pressure "+(w.pressure||"unknown")+" ("+(w.pressure_source||"unknown")+")",
    w.missing_sensors?.length?"Missing sensors "+w.missing_sensors.join(", "):"",
    ...Object.entries(w.share||{}).map(([p,n])=>p+" share "+bytes(n))
  ].filter(Boolean).join(" · "));
  budgetFields(s);
  render("pools",s.pools,p=>p.id+" · Measured "+bytes(p.in_use)+" / "+bytes(p.budget)+" budget · Available "+bytes(p.available));
  render("groups",s.groups,g=>(g.model?g.model+" · ":"")+"Group "+g.id+" · "+g.service_class+" · "+g.request_ids.length+" requests · Forecast padding "+g.padding_percent.toFixed(1)+"%"+(g.paused?" · Paused":""));
  const detail=r=>[r.id,r.model,r.client_id,r.service_class,r.state,r.prompt_tokens+" input tokens",r.generated_tokens+" generated",reasons[r.reason]||r.reason].filter(Boolean).join(" · ");
  render("active",s.requests.filter(r=>r.state!=="queued"),detail);
  render("queue",s.requests.filter(r=>r.state==="queued"),detail);
}
function reset(){
  revision++;key="";clearTimeout(timer);age=null;failed=false;reasons={};
  document.body.classList.remove("stale");
  for(const id of ["worker","pools","groups","active","queue"])$(id).textContent="No report";
  $("tools").hidden=$("settings").hidden=true;generation=null;forget();
  $("amounts").replaceChildren();delete $("amounts").dataset.names;
  $("aliases").replaceChildren();delete $("aliases").dataset.names;
  set($("notice"),"");$("pause").disabled=true;
}
async function poll(){
  if(!key||paused||document.hidden||polling)return;
  polling=true;const rev=revision;
  try{
    const res=await fetch("/api/status",{headers:auth(key),cache:"no-store",signal:AbortSignal.timeout(8000)});
    if(rev!==revision)return;
    if([401,403].includes(res.status)){reset();set($("fresh"),"Operator key refused.");return}
    if(!res.ok)throw Error();
    const data=await res.json();if(rev!==revision)return;
    if(data.report_age_s==null){set($("worker"),data.state||"Waiting for worker");throw Error()}
    draw(data);age=performance.now()-1000*data.report_age_s;failed=false;delay=2000;
  }catch{if(rev===revision){failed=true;delay=Math.min(delay*2,30000)}}
  finally{polling=false;freshness();if(key&&!paused&&!document.hidden)timer=setTimeout(poll,rev===revision?delay:0)}
}
$("connect").onsubmit=e=>{
  e.preventDefault();reset();key=$("operator").value;$("operator").value="";paused=false;delay=2000;
  $("pause").disabled=false;set($("pause"),"Pause");poll();
};
$("pause").onclick=()=>{paused=!paused;clearTimeout(timer);set($("pause"),paused?"Resume":"Pause");freshness();poll()};
document.addEventListener("visibilitychange",()=>{clearTimeout(timer);poll()});
$("chat").onsubmit=async event=>{
  event.preventDefault();if($("send").disabled)return;
  const controller=new AbortController();
  $("send").disabled=true;$("stop").disabled=false;$("stop").onclick=()=>controller.abort();
  set($("reply"),"");set($("progress"),"Waiting for admission…");
  try{
    const res=await fetch("/v1/chat/completions",{method:"POST",signal:controller.signal,
      headers:{...auth($("client").value),"Content-Type":"application/json","X-Queue-Events":"1"},
      body:JSON.stringify({model:$("model").value,messages:[{role:"user",content:$("prompt").value}],stream:true})});
    if(!res.ok){if([401,403].includes(res.status))$("client").value="";throw Error("HTTP "+res.status)}
    let buffer="";
    for await(const chunk of res.body.pipeThrough(new TextDecoderStream())){
      buffer+=chunk;
      const lines=buffer.split("\n");buffer=lines.pop();
      for(const raw of lines){
        const line=raw.trim();
        if(line.startsWith(":")){
          const reason=line.match(/reason=([a-z_]+)/)?.[1];
          if(reason)set($("progress"),reasons[reason]||reason);
        }
        if(!line.startsWith("data:"))continue;
        const data=line.slice(5).trim();
        if(data==="[DONE]"){set($("progress"),"Completed.");return}
        const msg=JSON.parse(data);
        if(msg.error)throw Error(msg.error.message||"Worker error");
        const text=msg.choices?.[0]?.delta?.content;
        if(text){set($("progress"),"Receiving reply…");$("reply").append(document.createTextNode(text))}
      }
    }
    throw Error("Connection ended early");
  }catch(err){set($("progress"),"Incomplete · "+(controller.signal.aborted?"Stopped":err.message))}
  finally{$("send").disabled=false;$("stop").disabled=true}
};
