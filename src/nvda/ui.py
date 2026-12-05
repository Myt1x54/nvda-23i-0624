"""Single-file status page + replay connection popup served at GET / for browsers (D26). No external assets."""

INDEX_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NVDA Market Intelligence · 23I-0624</title>
<style>
:root{--bg:#0f1115;--card:#171a21;--line:#262b36;--fg:#e6e8ee;--mut:#9aa3b2;--acc:#76b900;--bad:#e5484d;--warn:#f5a524}
*{box-sizing:border-box}body{margin:0;font:15px/1.45 system-ui,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--fg)}
header{display:flex;align-items:center;justify-content:space-between;padding:18px 24px;border-bottom:1px solid var(--line)}
h1{font-size:18px;margin:0}h1 b{color:var(--acc)}.mut{color:var(--mut)}
main{max-width:1100px;margin:0 auto;padding:20px 24px;display:grid;gap:16px;grid-template-columns:repeat(auto-fit,minmax(250px,1fr))}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px}
.card h2{font-size:12px;letter-spacing:.06em;text-transform:uppercase;color:var(--mut);margin:0 0 10px}
.big{font-size:28px;font-weight:650}.row{display:flex;justify-content:space-between;gap:12px;padding:3px 0;border-bottom:1px dashed var(--line)}
.row:last-child{border:0}.row span:last-child{font-family:ui-monospace,Consolas,monospace;text-align:right;word-break:break-all}
.pill{display:inline-block;padding:2px 10px;border-radius:99px;font-size:13px;font-weight:600;background:#222;border:1px solid var(--line)}
.ok{color:var(--acc)}.bad{color:var(--bad)}.warn{color:var(--warn)}.wide{grid-column:1/-1}
button{background:var(--acc);color:#0b0d10;border:0;border-radius:8px;padding:9px 14px;font-weight:650;cursor:pointer}
button.sec{background:transparent;color:var(--fg);border:1px solid var(--line)}button:disabled{opacity:.5;cursor:default}
pre{margin:0;white-space:pre-wrap;word-break:break-all;font:12.5px/1.4 ui-monospace,Consolas,monospace;color:#cfd5df}
#modal{position:fixed;inset:0;background:rgba(0,0,0,.6);display:none;align-items:center;justify-content:center;padding:16px}
#modal .box{background:var(--card);border:1px solid var(--line);border-radius:12px;max-width:520px;width:100%;padding:22px}
#modal h3{margin:0 0 4px}label{display:block;font-size:13px;color:var(--mut);margin:12px 0 4px}
input{width:100%;padding:9px 10px;border-radius:8px;border:1px solid var(--line);background:#0f1115;color:var(--fg);font:14px ui-monospace,Consolas,monospace}
.actions{display:flex;gap:8px;justify-content:flex-end;margin-top:16px}#msg{margin-top:10px;font-size:13px;min-height:18px}
a{color:var(--acc)}
</style></head><body>
<header><h1><b>NVDA</b> Market Intelligence <span class="mut">· roll 23I-0624</span></h1>
<div><span id="mode" class="pill">…</span> <button class="sec" onclick="openModal()">Connection</button></div></header>
<main>
 <div class="card"><h2>Agent state</h2><div id="state" class="big">…</div><div class="mut" id="lastaction"></div></div>
 <div class="card"><h2>Latest prediction</h2><div id="dir" class="big">—</div><div class="mut" id="prob"></div></div>
 <div class="card"><h2>Serving model</h2><div id="model" class="big">—</div><div class="mut" id="ready"></div></div>
 <div class="card"><h2>Drift</h2><div id="drift" class="big">—</div><div class="mut">PSI per-feature p99 thresholds · rolling Brier</div></div>
 <div class="card wide"><h2>Replay connection</h2><div id="conn"></div></div>
 <div class="card wide"><h2>Latest prediction envelope (exact payload submitted)</h2><pre id="payload">no prediction attempted yet</pre></div>
 <div class="card wide"><h2>Counters (from /metrics)</h2><div id="counters"></div>
  <div class="mut" style="margin-top:8px">Endpoints: <a href="/health">/health</a> · <a href="/ready">/ready</a> · <a href="/prediction/latest">/prediction/latest</a> · <a href="/agent/status">/agent/status</a> · <a href="/metrics">/metrics</a> · <a href="https://github.com/Myt1x54/nvda-23i-0624">repo</a></div></div>
</main>

<div id="modal"><div class="box">
 <h3>Connect to the market replay server</h3>
 <div class="mut">Paste the server link and your token. The session ID is read from the server automatically.
 The token is stored only on this service's private state volume and is never shown again.</div>
 <label>Market API URL (base URL, without /v1)</label><input id="f_url" placeholder="https://instructor-server.example" autocomplete="off">
 <label>Token</label><input id="f_token" type="password" placeholder="bearer token" autocomplete="off">
 <label>Session ID <span class="mut">(auto-filled from the server)</span></label><input id="f_session" placeholder="detected after Test" autocomplete="off">
 <label>Roll number</label><input id="f_roll" value="23I-0624" disabled>
 <div id="curwrap" style="display:none"><label>Current token (required to change an existing connection)</label><input id="f_cur" type="password" autocomplete="off"></div>
 <div id="msg" class="mut"></div>
 <div class="actions"><button class="sec" onclick="closeModal()">Close</button><button class="sec" id="b_test" onclick="testConn()">Test</button><button id="b_go" onclick="applyConn()">Connect &amp; start</button></div>
</div></div>

<script>
const $=id=>document.getElementById(id);const esc=v=>String(v??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));let CONF=null,autoOpened=false;
function q(names){const p=new URLSearchParams(location.search);for(const n of names){if(p.get(n))return p.get(n)}return ""}
function splitLink(){ // a pasted link may carry ?token=...&session_id=... ; move them into their fields
  const v=$("f_url").value.trim();if(!v.includes("?"))return;try{const u=new URL(v);const p=u.searchParams;
  const t=p.get("token")||p.get("market_api_token");const s=p.get("session_id")||p.get("session");
  if(t&&!$("f_token").value)$("f_token").value=t;if(s&&!$("f_session").value)$("f_session").value=s;
  $("f_url").value=u.origin+u.pathname.replace(/\/v1\/?$/,"").replace(/\/$/,"");}catch(e){}}
function openModal(){$("modal").style.display="flex";$("curwrap").style.display=(CONF&&CONF.configured)?"block":"none";
  if(CONF&&CONF.market_api_url&&!$("f_url").value)$("f_url").value=CONF.market_api_url}
function closeModal(){$("modal").style.display="none"}
function msg(t,c){$("msg").className=c||"mut";$("msg").textContent=t}
async function post(path,body){const r=await fetch(path,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  let j={};try{j=await r.json()}catch(e){}return [r.status,j]}
async function testConn(){splitLink();msg("Contacting server…");$("b_test").disabled=true;
  try{const [st,j]=await post("/config/test",{market_api_url:$("f_url").value,market_api_token:$("f_token").value});
  if(j.ok){$("f_session").value=j.session.session_id;msg("Connected: session "+j.session.session_id+" · phase "+j.session.phase+" · "+(j.session.symbol||""),"ok")}
  else msg("Server check failed ("+(j.http_status??st)+"): "+(j.error||"error"),"bad")}finally{$("b_test").disabled=false}}
async function applyConn(){splitLink();msg("Applying…");$("b_go").disabled=true;
  try{const [st,j]=await post("/config",{market_api_url:$("f_url").value,market_api_token:$("f_token").value,
    session_id:$("f_session").value||null,current_token:$("f_cur").value||null});
  if(st===200&&j.ok){msg("Connected. The agent is now polling session "+j.session_id+".","ok");$("f_token").value="";$("f_cur").value="";setTimeout(closeModal,1200);refresh()}
  else msg("Not applied ("+st+"): "+(j.error||"error"),"bad")}finally{$("b_go").disabled=false}}
function metric(text,name,label){const re=new RegExp("^"+name+(label?"\\{[^}]*"+label+"[^}]*\\}":"")+"\\s+([0-9.eE+-]+)","m");const m=text.match(re);return m?Number(m[1]):0}
async function j(path){try{const r=await fetch(path,{cache:"no-store"});return r.ok?await r.json():null}catch(e){return null}}
async function refresh(){
  const [st,cf,pr,rd]=await Promise.all([j("/agent/status"),j("/config"),j("/prediction/latest"),fetch("/ready").then(r=>r.json()).catch(()=>null)]);
  CONF=cf;
  if(st){$("state").textContent=st.state;$("state").className="big "+(["CONFIG_ERROR","ERROR"].includes(st.state)?"bad":"ok");
    $("lastaction").textContent="last action: "+(st.last_action||"—")+" · last event: "+(st.last_event_id||"—")+" · receipt: "+(st.last_receipt_id||"—");
    $("model").textContent=st.model_version||"—";$("drift").textContent=st.drift_detected?"DETECTED":"none";$("drift").className="big "+(st.drift_detected?"warn":"ok")}
  if(rd)$("ready").textContent="ready: "+rd.ready;
  if(cf){$("mode").textContent=cf.mode.toUpperCase()+(cf.configured?" · connected":"");
    $("conn").innerHTML=cf.configured?`<div class="row"><span>Server</span><span>${esc(cf.market_api_url)}</span></div><div class="row"><span>Session</span><span>${esc(cf.session_id)}</span></div><div class="row"><span>Token</span><span>set (hidden)</span></div>`
      :(cf.configurable?`<span class="warn">Not connected.</span> Click <b>Connection</b> to enter the replay server link and token.`:`<span class="mut">Offline mode (DATA_MODE=offline): uses the local CSV only and never contacts the market API.</span>`);
    if(!cf.configured&&cf.configurable&&!autoOpened){autoOpened=true;openModal()}}
  if(pr&&pr.status){$("dir").textContent=pr.status==="PREDICTED"?pr.direction:"ABSTAINED";$("dir").className="big "+(pr.status==="PREDICTED"?"ok":"warn");
    $("prob").textContent=pr.status==="PREDICTED"?("P(up) = "+pr.probability_up+" · as_of "+pr.as_of+" → "+(pr.target_date||"—")):("reason: "+pr.reason_code);
    $("payload").textContent=JSON.stringify(pr,null,2)}
  try{const t=await (await fetch("/metrics",{cache:"no-store"})).text();
    const rows=[["Predictions accepted (PREDICTED)",metric(t,"nvda_predictions_total",'status="PREDICTED"')],["Abstentions accepted",metric(t,"nvda_predictions_total",'status="ABSTAINED"')],
      ["Data validation failures",metric(t,"nvda_data_validation_failures_total")],["Submission failures",metric(t,"nvda_submission_failures_total")],
      ["Retrains promoted",metric(t,"nvda_model_retrains_total",'outcome="promoted"')],["Retrains rejected",metric(t,"nvda_model_retrains_total",'outcome="rejected"')]];
    $("counters").innerHTML=rows.map(r=>`<div class="row"><span>${r[0]}</span><span>${r[1]}</span></div>`).join("")}catch(e){}
}
$("f_url").value=q(["market_api_url","api","url","server"]);$("f_token").value=q(["market_api_token","token"]);$("f_session").value=q(["session_id","session"]);
if($("f_url").value&&$("f_token").value&&!$("f_session").value)setTimeout(testConn,300);
refresh();setInterval(refresh,5000);
</script></body></html>
"""
