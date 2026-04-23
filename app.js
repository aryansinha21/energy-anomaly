'use strict';
const $=id=>document.getElementById(id),
fmt=(n,d=1)=>n.toLocaleString('en-IN',{minimumFractionDigits:d,maximumFractionDigits:d}),
fmtDate=d=>{if(!(d instanceof Date)||isNaN(d))return'—';return d.toLocaleString('en-IN',{month:'short',day:'numeric',hour:'2-digit',minute:'2-digit'})};

let state={rawData:[],anomalies:[],stats:null,method:'rolling_zscore',sensitivity:.05,windowHours:168,profile:'residential',costRate:8,isLive:false,liveTimer:null,liveCount:0,healthScore:50};
let mainChart=null,distChart=null,hourlyChart=null,sevChart=null;

const C={normal:'rgba(56,189,248,.85)',anomaly:'rgba(244,63,94,1)',line:'rgba(56,189,248,.6)',fill:'rgba(56,189,248,.05)',thresh:'rgba(245,158,11,.7)',grid:'rgba(99,132,255,.07)',tick:'#4a5a7a'};
const ICONS={
success:'<svg class="toast-icon" viewBox="0 0 20 20" fill="currentColor"><path fill-rule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zm3.707-9.293a1 1 0 00-1.414-1.414L9 10.586 7.707 9.293a1 1 0 00-1.414 1.414l2 2a1 1 0 001.414 0l4-4z" clip-rule="evenodd"/></svg>',
error:'<svg class="toast-icon" viewBox="0 0 20 20" fill="currentColor"><path fill-rule="evenodd" d="M18 10a8 8 0 11-16 0 8 8 0 0116 0zM8.707 7.293a1 1 0 00-1.414 1.414L8.586 10l-1.293 1.293a1 1 0 101.414 1.414L10 11.414l1.293 1.293a1 1 0 001.414-1.414L11.414 10l1.293-1.293a1 1 0 00-1.414-1.414L10 8.586 8.707 7.293z" clip-rule="evenodd"/></svg>',
info:'<svg class="toast-icon" viewBox="0 0 20 20" fill="currentColor"><path fill-rule="evenodd" d="M18 10a8 8 0 11-16 0 8 8 0 0116 0zm-7-4a1 1 0 11-2 0 1 1 0 012 0zM9 9a1 1 0 000 2v3a1 1 0 001 1h1a1 1 0 100-2v-3a1 1 0 00-1-1H9z" clip-rule="evenodd"/></svg>'};

function showToast(m,t='info'){const e=document.createElement('div');e.className=`toast toast--${t}`;e.innerHTML=`${ICONS[t]||ICONS.info}<span>${m}</span>`;$('toast-container').appendChild(e);setTimeout(()=>{e.classList.add('toast-fade-out');setTimeout(()=>e.remove(),400)},3500)}
function animVal(el,target,isF){if(!el)return;const s=parseFloat(el.dataset.val||0);el.dataset.val=target;const t0=performance.now();const tick=now=>{const p=Math.min((now-t0)/700,1),e=1-Math.pow(1-p,3),c=s+(target-s)*e;el.textContent=isF?fmt(c):Math.round(c).toLocaleString('en-IN');if(p<1)requestAnimationFrame(tick)};requestAnimationFrame(tick)}

/* API */
async function loadData(profile){
  if(profile)state.profile=profile;
  $('upload-progress').style.display='block';$('progress-bar').style.width='30%';$('progress-label').textContent=`Loading ${state.profile}…`;
  try{
    const r=await fetch(`/api/generate?profile=${state.profile}&windowHours=${state.windowHours}`);
    if(!r.ok)throw new Error('Server error');const j=await r.json();
    $('progress-bar').style.width='60%';$('progress-label').textContent='Running ML…';
    state.rawData=j.data.map(d=>({ts:new Date(d.ts),value:d.value,isInjected:d.isInjected||false}));
    await runDetection();
    $('upload-section').style.display='none';$('dashboard').style.display='';
    $('data-info-text').textContent=`${state.profile} — ${state.rawData.length} readings`;
    showToast(`Loaded ${state.profile} (${state.rawData.length} pts)`,'success');
  }catch(e){console.error(e);showToast('Load failed: '+e.message,'error')}
  finally{$('upload-progress').style.display='none';$('progress-bar').style.width='0%'}
}

async function runDetection(){
  if(!state.rawData.length)return;
  try{
    const r=await fetch('/api/detect',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({data:state.rawData.map(d=>({ts:d.ts instanceof Date?d.ts.toISOString():d.ts,value:d.value,isInjected:d.isInjected||false})),method:state.method,sensitivity:state.sensitivity,window:state.windowHours,profile:state.profile})});
    if(!r.ok)throw new Error('Detection failed');const j=await r.json();
    applyResults(j);
    fetchPatterns();fetchCost();fetchRecommendations();
  }catch(e){console.error(e);showToast('Detection error','error')}
}

async function handleFileUpload(file){
  $('upload-progress').style.display='block';$('progress-bar').style.width='40%';$('progress-label').textContent='Uploading…';
  const fd=new FormData();fd.append('file',file);fd.append('method',state.method);fd.append('sensitivity',String(state.sensitivity));fd.append('window',String(state.windowHours));
  try{const r=await fetch('/api/upload',{method:'POST',body:fd});if(!r.ok)throw new Error(await r.text());const j=await r.json();state.profile='uploaded';applyResults(j);$('upload-section').style.display='none';$('dashboard').style.display='';showToast('File analyzed','success');fetchPatterns();fetchCost();fetchRecommendations()}catch(e){showToast('Upload failed','error')}finally{$('upload-progress').style.display='none';$('progress-bar').style.width='0%'}
}

function applyResults(j){
  state.rawData=j.data.map(d=>({...d,ts:new Date(d.ts)}));state.anomalies=j.anomalies.map(d=>({...d,ts:new Date(d.ts)}));state.stats=j.stats;state.healthScore=j.healthScore||50;
  updateKPIs();renderMainChart();renderDistChart();updateAnomalyTable();updateStats();renderHealthRing();renderSeverityChart();
}

async function fetchPatterns(){
  try{const r=await fetch('/api/patterns',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({data:state.rawData.map(d=>({ts:d.ts instanceof Date?d.ts.toISOString():d.ts,value:d.value}))})});if(!r.ok)return;const j=await r.json();renderHourlyChart(j.hourly);renderHeatmap(j.heatmap,j.dayNames)}catch(e){console.error(e)}
}

async function fetchCost(){
  try{const ai=state.anomalies.map(a=>a.index).filter(i=>i!=null);const r=await fetch('/api/cost',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({data:state.rawData.map(d=>({ts:d.ts instanceof Date?d.ts.toISOString():d.ts,value:d.value})),rate:state.costRate,anomalyIndices:ai})});if(!r.ok)return;const j=await r.json();updateCostPanel(j)}catch(e){console.error(e)}
}

async function fetchRecommendations(){
  try{const r=await fetch('/api/recommendations',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({data:state.rawData.map(d=>({ts:d.ts instanceof Date?d.ts.toISOString():d.ts,value:d.value})),anomalies:state.anomalies.map(a=>({...a,ts:a.ts instanceof Date?a.ts.toISOString():a.ts})),stats:state.stats||{},profile:state.profile})});if(!r.ok)return;const j=await r.json();renderRecommendations(j.recommendations)}catch(e){console.error(e)}
}

/* RENDERING */
function updateKPIs(){
  const v=state.rawData.map(d=>d.value),t=v.reduce((a,b)=>a+b,0),avg=v.length?t/v.length:0,pk=v.length?Math.max(...v):0;
  animVal($('kpi-total'),t,true);animVal($('kpi-anomalies'),state.anomalies.length,false);animVal($('kpi-avg'),avg,true);animVal($('kpi-peak'),pk,true);
  $('anomaly-count-badge').textContent=`${state.anomalies.length} found`;
  $('kpi-model').textContent=$('select-method').options[$('select-method').selectedIndex].text;
  const p=v.length?state.anomalies.length/v.length:0;
  $('kpi-anomalies').style.color=p>.1?'var(--accent-red)':p>.05?'var(--accent-orange)':'var(--text-primary)';
}

function renderHealthRing(){
  const cv=$('health-ring'),ctx=cv.getContext('2d'),s=state.healthScore,cx=70,cy=70,r=55,lw=10;
  ctx.clearRect(0,0,140,140);
  ctx.beginPath();ctx.arc(cx,cy,r,0,2*Math.PI);ctx.strokeStyle='rgba(99,132,255,.1)';ctx.lineWidth=lw;ctx.stroke();
  const color=s>=80?'#10b981':s>=60?'#38bdf8':s>=40?'#f59e0b':'#f43f5e';
  const end=-Math.PI/2+(2*Math.PI*s/100);
  ctx.beginPath();ctx.arc(cx,cy,r,-Math.PI/2,end);ctx.strokeStyle=color;ctx.lineWidth=lw;ctx.lineCap='round';ctx.stroke();
  $('health-score-num').textContent=s;$('health-score-num').style.background=`linear-gradient(135deg,${color},${color}88)`;$('health-score-num').style.webkitBackgroundClip='text';$('health-score-num').style.webkitTextFillColor='transparent';
  $('health-status').textContent=s>=80?'Excellent health':s>=60?'Good — minor issues':s>=40?'Needs attention':'Critical — act now';
}

function renderMainChart(){
  const d=state.rawData,s=state.stats;if(!d.length||!s)return;
  const labels=d.map(x=>fmtDate(x.ts)),vals=d.map(x=>x.value);
  const sig=3.5-(state.sensitivity-.01)*(2/.24),upper=s.mean+sig*s.std;
  if(mainChart)mainChart.destroy();
  mainChart=new Chart($('main-chart').getContext('2d'),{type:'line',data:{labels,datasets:[
    {label:'Energy (kW)',data:vals,borderColor:C.line,borderWidth:1.5,fill:{target:'origin',above:C.fill},pointBackgroundColor:d.map(x=>x._flagged?C.anomaly:C.normal),pointBorderColor:d.map(x=>x._flagged?'rgba(244,63,94,.4)':'transparent'),pointBorderWidth:2,pointRadius:d.map(x=>x._flagged?6:2),pointHoverRadius:d.map(x=>x._flagged?9:4),tension:.35,segment:{borderColor:ctx=>{const p=d[ctx.p1DataIndex];return p&&p._flagged?'rgba(244,63,94,.5)':C.line}}},
    {label:'Threshold',data:Array(vals.length).fill(upper),borderColor:C.thresh,borderWidth:1,borderDash:[6,4],pointRadius:0,fill:false,tension:0},
    {label:'Mean',data:Array(vals.length).fill(s.mean),borderColor:'rgba(99,102,241,.4)',borderWidth:1,borderDash:[3,3],pointRadius:0,fill:false,tension:0}
  ]},options:{responsive:true,maintainAspectRatio:false,animation:{duration:500},interaction:{mode:'index',intersect:false},plugins:{legend:{display:false},tooltip:{backgroundColor:'rgba(13,21,38,.95)',borderColor:'rgba(99,132,255,.2)',borderWidth:1,padding:12,titleColor:'#e8edf7',bodyColor:'#8899bb',callbacks:{label:item=>{if(item.datasetIndex===0){const p=d[item.dataIndex];return` ${item.parsed.y.toFixed(2)} kW${p&&p._flagged?' ⚠ ANOMALY':''}`}return` ${item.dataset.label}: ${item.parsed.y.toFixed(2)}`}}}},scales:{x:{ticks:{color:C.tick,font:{size:9},maxTicksLimit:12,maxRotation:0},grid:{color:C.grid}},y:{ticks:{color:C.tick,font:{size:9},callback:v=>v.toFixed(0)+' kW'},grid:{color:C.grid}}}}});
}

function renderDistChart(){
  const vals=state.rawData.map(d=>d.value),s=state.stats;if(!vals.length||!s)return;
  const bins=20,mn=Math.min(...vals),mx=Math.max(...vals),w=(mx-mn)/bins||1,counts=Array(bins).fill(0),labels=[];
  for(let i=0;i<bins;i++)labels.push((mn+i*w+w/2).toFixed(1));
  for(const v of vals){let b=Math.floor((v-mn)/w);if(b>=bins)b=bins-1;if(b<0)b=0;counts[b]++}
  const sig=3.5-(state.sensitivity-.01)*(2/.24);
  const colors=labels.map(l=>{const z=Math.abs((parseFloat(l)-s.mean)/(s.std||1));return z>sig?'rgba(244,63,94,.7)':z>sig*.75?'rgba(245,158,11,.6)':'rgba(99,102,241,.55)'});
  if(distChart)distChart.destroy();
  distChart=new Chart($('dist-chart').getContext('2d'),{type:'bar',data:{labels,datasets:[{data:counts,backgroundColor:colors,borderRadius:3,borderSkipped:false}]},options:{responsive:true,maintainAspectRatio:false,plugins:{legend:{display:false}},scales:{x:{ticks:{color:C.tick,font:{size:8},maxTicksLimit:8},grid:{color:C.grid}},y:{ticks:{color:C.tick,font:{size:9}},grid:{color:C.grid}}}}});
}

function renderHourlyChart(hourly){
  if(!hourly)return;
  if(hourlyChart)hourlyChart.destroy();
  const labels=Array.from({length:24},(_,i)=>`${i}:00`);
  hourlyChart=new Chart($('hourly-chart').getContext('2d'),{type:'bar',data:{labels,datasets:[{data:hourly,backgroundColor:hourly.map((_,i)=>i>=8&&i<=18?'rgba(99,102,241,.6)':'rgba(56,189,248,.4)'),borderRadius:4,borderSkipped:false}]},options:{responsive:true,maintainAspectRatio:false,plugins:{legend:{display:false},tooltip:{callbacks:{label:i=>` ${i.parsed.y.toFixed(1)} kW avg`}}},scales:{x:{ticks:{color:C.tick,font:{size:8},maxTicksLimit:12},grid:{color:C.grid}},y:{ticks:{color:C.tick,font:{size:9},callback:v=>v.toFixed(0)},grid:{color:C.grid}}}}});
}

function renderSeverityChart(){
  const a=state.anomalies;if(!a.length){if(sevChart)sevChart.destroy();sevChart=null;return}
  const cr=a.filter(x=>x.severity==='critical').length,hi=a.filter(x=>x.severity==='high').length,md=a.filter(x=>x.severity==='medium').length;
  if(sevChart)sevChart.destroy();
  sevChart=new Chart($('severity-chart').getContext('2d'),{type:'doughnut',data:{labels:['Critical','High','Medium'],datasets:[{data:[cr,hi,md],backgroundColor:['rgba(244,63,94,.8)','rgba(245,158,11,.8)','rgba(99,102,241,.8)'],borderColor:'transparent',borderWidth:0}]},options:{responsive:true,maintainAspectRatio:false,cutout:'65%',plugins:{legend:{position:'bottom',labels:{color:'#8899bb',font:{size:11},padding:12}}}}});
}

function renderHeatmap(heatmap,dayNames){
  if(!heatmap)return;
  const cv=$('heatmap-canvas'),ctx=cv.getContext('2d');
  const W=cv.parentElement.clientWidth-32,H=200;cv.width=W;cv.height=H;
  const rows=7,cols=24,padL=40,padT=20,cw=(W-padL)/cols,ch=(H-padT)/rows;
  let mx=0;heatmap.forEach(r=>r.forEach(v=>{if(v>mx)mx=v}));
  ctx.clearRect(0,0,W,H);ctx.font='10px Inter';ctx.fillStyle='#4a5a7a';
  for(let h=0;h<24;h+=3)ctx.fillText(`${h}:00`,padL+h*cw+2,14);
  for(let d=0;d<7;d++){ctx.fillText(dayNames[d],2,padT+d*ch+ch/2+4);
    for(let h=0;h<24;h++){const v=heatmap[d][h],intensity=mx>0?v/mx:0;
      const r=Math.round(99+145*intensity),g=Math.round(102-40*intensity),b=Math.round(241-150*intensity);
      ctx.fillStyle=`rgba(${r},${g},${b},${.15+intensity*.7})`;ctx.beginPath();ctx.roundRect(padL+h*cw+1,padT+d*ch+1,cw-2,ch-2,3);ctx.fill()}}
}

function updateCostPanel(j){
  $('cost-total').textContent=`₹${fmt(j.totalCost)}`;$('cost-normal').textContent=`₹${fmt(j.normalCost)}`;$('cost-anomaly').textContent=`₹${fmt(j.anomalyCost)}`;$('cost-kwh').textContent=`${fmt(j.totalKwh)} kWh`;
  const days=j.daily?j.daily.length:1;$('cost-daily-avg').textContent=`₹${fmt(j.totalCost/Math.max(days,1))}`;
  $('kpi-cost').textContent=`₹${fmt(j.totalCost,0)}`;
}

function renderRecommendations(recs){
  const g=$('recs-grid');if(!recs||!recs.length){g.innerHTML='<p style="color:var(--text-muted);padding:1rem">No recommendations yet.</p>';return}
  const icons={alert:'⚠️',check:'✅',zap:'⚡',moon:'🌙',trending:'📈',clock:'🕐',building:'🏢','arrow-down':'📉'};
  g.innerHTML=recs.map(r=>`<div class="rec-card animate-in"><div class="rec-icon rec-icon--${r.severity}">${icons[r.icon]||'💡'}</div><div class="rec-body"><p class="rec-title">${r.title}</p><p class="rec-text">${r.text}</p></div></div>`).join('');
}

function updateAnomalyTable(){
  const tb=$('anomaly-tbody'),a=state.anomalies;
  if(!a.length){tb.innerHTML='<tr><td colspan="6" class="table-empty">No anomalies detected.</td></tr>';return}
  tb.innerHTML=a.map(x=>`<tr class="animate-in"><td>${fmtDate(x.ts)}</td><td>${(x.value||0).toFixed(2)}</td><td>${(x.zScore||0).toFixed(3)}</td><td><span class="severity severity--${x.severity}">${x.severity}</span></td><td><span class="anom-type anom-type--${x.type}">${x.type}</span></td><td class="cause-cell">${x.cause||'—'}</td></tr>`).join('');
}

function updateStats(){
  const s=state.stats,d=state.rawData;if(!s)return;
  const sig=3.5-(state.sensitivity-.01)*(2/.24);
  const items=[{n:'Mean',v:s.mean.toFixed(2),u:'kW'},{n:'Std Dev',v:s.std.toFixed(2),u:'σ'},{n:'Median',v:s.median.toFixed(2),u:'kW'},{n:'Q1',v:s.q1.toFixed(2),u:'kW'},{n:'Q3',v:s.q3.toFixed(2),u:'kW'},{n:'IQR',v:s.iqr.toFixed(2),u:'kW'},{n:'Min',v:s.min.toFixed(2),u:'kW'},{n:'Max',v:s.max.toFixed(2),u:'kW'},{n:'Readings',v:d.length,u:'pts'},{n:'Upper',v:(s.mean+sig*s.std).toFixed(2),u:'kW'},{n:'Lower',v:Math.max(0,s.mean-sig*s.std).toFixed(2),u:'kW'},{n:'Anom%',v:d.length?((state.anomalies.length/d.length)*100).toFixed(1):'0',u:'%'}];
  $('stats-grid').innerHTML=items.map(i=>`<div class="stat-item animate-in"><p class="stat-name">${i.n}</p><p class="stat-val">${i.v}</p><p class="stat-unit">${i.u}</p></div>`).join('');
}

/* LIVE */
function startLive(){if(state.isLive)return;state.isLive=true;state.liveCount=0;$('live-badge').classList.add('is-live');$('live-label').textContent='LIVE';$('btn-live-toggle').innerHTML='<svg viewBox="0 0 20 20" fill="currentColor" style="width:15px;height:15px"><path fill-rule="evenodd" d="M18 10a8 8 0 11-16 0 8 8 0 0116 0zM7 8a1 1 0 012 0v4a1 1 0 11-2 0V8zm5-1a1 1 0 00-1 1v4a1 1 0 102 0V8a1 1 0 00-1-1z" clip-rule="evenodd"/></svg> Stop';$('btn-live-toggle').classList.replace('btn-primary','btn-danger');showToast('Live feed started','info');
  state.liveTimer=setInterval(async()=>{const prev=state.rawData.length?state.rawData[state.rawData.length-1].value:50;const h=new Date().getHours();const base=40+30*Math.sin((h-6)*Math.PI/12);const v=+Math.max(2,prev*.7+base*.3+(Math.random()-.5)*10+(Math.random()<.05?(Math.random()*60+30)*(Math.random()<.5?1:-1):0)).toFixed(2);state.rawData.push({ts:new Date(),value:v,isInjected:false});if(state.rawData.length>300)state.rawData.shift();state.liveCount++;await runDetection()},3000)}
function stopLive(){if(!state.isLive)return;state.isLive=false;clearInterval(state.liveTimer);$('live-badge').classList.remove('is-live');$('live-label').textContent='OFFLINE';$('btn-live-toggle').innerHTML='<svg viewBox="0 0 20 20" fill="currentColor" style="width:15px;height:15px"><path fill-rule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zM9.555 7.168A1 1 0 008 8v4a1 1 0 001.555.832l3-2a1 1 0 000-1.664l-3-2z" clip-rule="evenodd"/></svg> Live Feed';$('btn-live-toggle').classList.replace('btn-danger','btn-primary');showToast(`Live stopped (${state.liveCount} pts)`,'info')}

function exportCSV(){if(!state.anomalies.length){showToast('No anomalies','error');return}const h='Timestamp,Value,Score,Severity,Type,Cause\n';const rows=state.anomalies.map(a=>`"${fmtDate(a.ts)}",${a.value},${(a.zScore||0).toFixed(4)},${a.severity},${a.type},"${a.cause||''}"`).join('\n');const b=new Blob([h+rows],{type:'text/csv'});const u=URL.createObjectURL(b);Object.assign(document.createElement('a'),{href:u,download:`anomaly-report-${new Date().toISOString().slice(0,10)}.csv`}).click();URL.revokeObjectURL(u);showToast(`Exported ${state.anomalies.length} anomalies`,'success')}

/* EVENTS */
document.addEventListener('DOMContentLoaded',()=>{
  const zone=$('upload-zone'),inp=$('file-input');
  zone.addEventListener('dragover',e=>{e.preventDefault();zone.classList.add('drag-over')});
  zone.addEventListener('dragleave',()=>zone.classList.remove('drag-over'));
  zone.addEventListener('drop',e=>{e.preventDefault();zone.classList.remove('drag-over');if(e.dataTransfer.files.length)handleFileUpload(e.dataTransfer.files[0])});
  inp.addEventListener('change',()=>{if(inp.files.length)handleFileUpload(inp.files[0])});
  $('btn-browse').addEventListener('click',e=>{e.preventDefault();e.stopPropagation();inp.click()});
  $('demo-residential').addEventListener('click',()=>loadData('residential'));
  $('demo-industrial').addEventListener('click',()=>loadData('industrial'));
  $('demo-office').addEventListener('click',()=>loadData('office'));
  $('btn-clear-data').addEventListener('click',()=>{if(state.isLive)stopLive();$('dashboard').style.display='none';$('upload-section').style.display=''});
  $('btn-live-toggle').addEventListener('click',()=>state.isLive?stopLive():startLive());
  $('btn-run-ml').addEventListener('click',()=>runDetection());
  $('btn-export').addEventListener('click',exportCSV);
  $('select-method').addEventListener('change',e=>{state.method=e.target.value;runDetection();showToast(`Algorithm: ${e.target.options[e.target.selectedIndex].text}`,'info')});
  $('slider-sensitivity').addEventListener('input',e=>{state.sensitivity=parseFloat(e.target.value);$('sensitivity-val').textContent=`${Math.round(state.sensitivity*100)}%`});
  $('slider-sensitivity').addEventListener('change',()=>runDetection());
  $('slider-window').addEventListener('input',e=>{$('window-val').textContent=`${e.target.value} pts`});
  $('slider-window').addEventListener('change',e=>{state.windowHours=parseInt(e.target.value);if(state.isLive)stopLive();if(state.profile&&state.profile!=='uploaded')loadData(state.profile)});
  $('input-rate').addEventListener('input',e=>{state.costRate=parseFloat(e.target.value);$('rate-val').textContent=`₹${state.costRate}`});
  $('input-rate').addEventListener('change',()=>fetchCost());
  $('sensitivity-val').textContent=`${Math.round(state.sensitivity*100)}%`;
  $('window-val').textContent=`${state.windowHours} pts`;
  $('rate-val').textContent=`₹${state.costRate}`;
});
