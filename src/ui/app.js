"use strict";
const $=id=>document.getElementById(id);
const set=(el,value)=>{if(el.textContent!==value)el.textContent=value};
const bytes=n=>n==null?"unknown":(n/1048576).toLocaleString(undefined,{maximumFractionDigits:1})+" MiB";
const auth=key=>({Authorization:"Bearer "+key});
let key="", timer, revision=0, paused=false, delay=2000, age=null, failed=false, reasons={}, polling=false;
function freshness(){
  if(!key)return;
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
        const btn=document.createElement("button");btn.type="button";btn.textContent="Cancel";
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
    set(el.firstChild,describe(item));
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
      set(el.firstChild,"No longer in this list.");
      el.onfocusout=()=>el.remove();
    }else el.remove();
  }
  if(!root.children.length)set(root,"None");
}
function draw(s){
  reasons=s.reasons||{};
  if(!$("model").value&&s.model)$("model").value=s.model;
  set($("worker"),[s.model,s.state,s.state_reason,"Pressure "+s.pressure+" ("+(s.pressure_source||"unknown")+")",s.missing_sensors?.length?"Missing sensors "+s.missing_sensors.join(", "):""].filter(Boolean).join(" · "));
  render("pools",s.pools,p=>p.id+" · Measured "+bytes(p.in_use)+" / "+bytes(p.budget)+" budget · Available "+bytes(p.available));
  render("groups",s.groups,g=>"Group "+g.id+" · "+g.service_class+" · "+g.request_ids.length+" requests · Forecast padding "+g.padding_percent.toFixed(1)+"%"+(g.paused?" · Paused":""));
  const detail=r=>[r.id,r.client_id,r.service_class,r.state,r.prompt_tokens+" input tokens",r.generated_tokens+" generated",reasons[r.reason]||r.reason].filter(Boolean).join(" · ");
  render("active",s.requests.filter(r=>r.state!=="queued"),detail);
  render("queue",s.requests.filter(r=>r.state==="queued"),detail);
}
function reset(){
  revision++;key="";clearTimeout(timer);age=null;failed=false;reasons={};
  document.body.classList.remove("stale");
  for(const id of ["worker","pools","groups","active","queue"])$(id).textContent="No report";
  $("pause").disabled=true;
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
