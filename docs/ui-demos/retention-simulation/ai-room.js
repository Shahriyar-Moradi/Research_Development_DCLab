'use strict';
const byId=id=>document.getElementById(id);
const localAddress='http://127.0.0.1:8789/';
const units={delivery:'Available couriers',renewal:'Available call slots',price:'Maximum pilot exposures'};
const defaults={delivery:6,renewal:18,price:150};
const teams = {
  Business:['BU','Frame the decision'], 'Data Science':['DS','Check the evidence'],
  'Machine Learning':['ML','Run the analysis'], Sales:['SA','Confirm capacity'], Marketing:['MK','Review terms']
};
const recipient = {scope:'Data Science, Sales and Marketing',audit:'Machine Learning',simple:'Data Science and Business',
  enriched:'Data Science and Business',capacity:'Business',terms:'Business',brief:'Business owner',revise:'Sales and Marketing',
  approve:'Team workspace',consult:'Business owner'};
let teamFilter='All teams', preferRecording=new URLSearchParams(location.search).get('view')==='recording';
const stateKey='dclab-ai-case-';
let scenario='delivery', active=null, online=false, model='', busy=false, watching=false, clock=null, replay=false, replayIndex=0;
const node=(tag,text)=>{const n=document.createElement(tag);n.textContent=text;return n};
const eventTitle={scope:'Open the case',audit:'Check the prediction target',simple:'Run the first analysis',enriched:'Run the detailed analysis',
  capacity:'Confirm operating capacity',terms:'Review offer terms',brief:'Send the business proposal',revise:'Revise the brief',approve:'Record approval'};
function message(text){byId('activity').textContent=text}
function remember(id){
  try{if(id)localStorage.setItem(stateKey+scenario,id);else localStorage.removeItem(stateKey+scenario)}catch{}
}
function remembered(){try{return localStorage.getItem(stateKey+scenario)}catch{return null}}
async function api(path,body){
  const r=await fetch(path,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{});
  const data=await r.json();
  if(!r.ok)throw new Error(data.error||'Request failed.');
  return data;
}
function metrics(facts){
  const dl=node('dl','');
  for(const [name,value] of Object.entries(facts)){
    dl.append(node('dt',name.replaceAll('_',' ')),node('dd',Array.isArray(value)?value.join(name==='interval_95_eur'?' to ':', '):String(value)));
  }
  return dl;
}
function showEvents(){
  const feed=byId('feed'),facts=byId('facts');
  feed.replaceChildren();facts.replaceChildren();
  const events=active?.events||[];
  for(const event of events.slice().reverse()){
    const relevant = teamFilter==='All teams'||event.team===teamFilter;

    const card=node('article','');
    card.append(node('small',event.team+' → '+recipient[event.action]),node('h3',event.task||eventTitle[event.action]));
    if(event.action==='consult')card.append(node('p','Owner asked: '+event.result));
    card.append(node('p',event.handoff||event.result));
    if(event.reason){
      const details=node('details','');details.append(node('summary','Why this task?'),node('p',event.reason),node('p',event.result));card.append(details);
    }
    if(relevant)feed.append(card);
    if(Object.keys(event.evidence).length){
      const group=node('div','');group.className='fact';
      group.append(node('small',event.team),node('h3',event.task||eventTitle[event.action]),metrics(event.evidence));
      facts.append(group);
    }
  }
  if(!feed.childElementCount)feed.append(node('p',teamFilter==='All teams'?'The first turn opens the case and briefs the other desks.':teamFilter+' has not returned a handoff yet.'));
  if(!facts.childElementCount)facts.append(node('p','Computed values and verified constraints appear as teams return their work.'));
}
function stopWatch(){watching=false;clearTimeout(clock)}
function replayData(){return scenarioReplays.find(r=>r.scenario===scenario)}
function render(){
  const c=scenarioCatalog[scenario],status=active?.status;
  const ev=active?.events||[];
  for(const b of byId('teamDesks').children){
    const n=ev.filter(e=>e.team===b.dataset.team).length;
    b.querySelector('small').textContent=n ? n+(n===1?' handoff':' handoffs') : teams[b.dataset.team][1];
    b.setAttribute('aria-pressed',String(b.dataset.team===teamFilter));
  }
  byId('feedTeam').value=teamFilter;
  byId('switchMode').hidden=!online||!replayData();
  byId('switchMode').disabled=busy;
  byId('switchMode').textContent=replay?'Return to live case':'Watch a recorded case';
  byId('askTeam').disabled=byId('askDesk').disabled=byId('askText').disabled=replay||busy||!active||status==='approved';
  byId('askHint').textContent=replay?'Switch to a live case to ask a new question.':'The chosen team answers using its shared case history.';
  byId('name').textContent=c.title;byId('question').textContent=c.question;byId('target').replaceChildren(node('small','Decision target'),node('p',c.target));
  byId('limitLabel').textContent=units[scenario];
  byId('provider').textContent=replay?'Recorded AI session':online?'OpenRouter · '+model:'Offline';
  byId('status').textContent=({review:'Awaiting owner approval',approved:'Approved',working:'In progress'})[status]||'Ready to start';
  byId('stepLive').textContent=replay?'Next recorded turn':'Run one AI turn';
  byId('watch').textContent=watching?'Pause after this turn':replay?'Play recording':'Watch until review';
  const cannotRun=!active||status!=='working'||(!online&&!replay);
  byId('stepLive').disabled=busy||watching||cannotRun;
  byId('watch').disabled=!watching&&(busy||cannotRun);
  byId('refresh').hidden=replay||!active;
  byId('refresh').disabled=busy;
  byId('approve').disabled=busy||status!=='review'||!active?.limit;
  byId('approve').textContent=replay?'Show recorded approval':'Approve simulation';
  byId('newCase').hidden=!active||replay;
  byId('newCase').disabled=busy;
  byId('limit').disabled=byId('instruction').disabled=replay||busy||status==='approved';
  byId('submit').textContent=active?'Request revision':'Start live case';
  byId('submit').hidden=replay;
  byId('submit').disabled=!online||busy||status==='approved';
  byId('download').disabled=!active?.events.length;
  for(const b of byId('library').children){b.disabled=busy;b.setAttribute('aria-pressed',String(b.dataset.scenario===scenario))}
  showEvents();
}
async function select(id){
  stopWatch();scenario=id;active=null;replayIndex=0;replay=false;message('');
  byId('limit').value=defaults[id];byId('instruction').value='';
  teamFilter='All teams';byId('askText').value='';
  const stored=online&&!preferRecording&&remembered();
  if(stored){
    busy=true;render();
    try{active=await api('/api/case/'+encodeURIComponent(stored));fields()}
    catch{message('The saved case could not be loaded. Start a fresh case or refresh the page.')}
    finally{busy=false}
  }
  if((!online||preferRecording)&&replayData()){
    replay=true;const recorded=replayData();
    active={scenario,limit:recorded.limit,events:[],status:'working',note:''};
    fields();
  }
  render();
}
function fields(){byId('limit').value=active.limit;byId('instruction').value=active.note||''}
async function command(cmd,automatic=false){
  if(busy)return;
  if(!automatic)stopWatch();
  const question=byId('askText').value.trim();
  if(cmd==='consult'&&!question){message('Enter a question for the team.');byId('askText').focus();return}
  if(replay){
    const e=replayData().events[replayIndex];
    if(!e || (cmd==='approve')!==(e.action==='approve'))return;
    active.events.push(e);replayIndex++;
    const nextEvent=replayData().events[replayIndex];
    active.status=e.action==='approve'?'approved':nextEvent?.action==='approve'?'review':'working';
    if(active.status!=='working')stopWatch();
    render();return;
  }
  busy=true;render();message(cmd==='step'?'Coordinator and team specialist are working…':cmd==='consult'?'The team is reviewing your question…':'Saving the case…');
  try{
    active=await api('/api/turn',{command:cmd,scenario,id:active?.id,revision:active?.revision,limit:byId('limit').valueAsNumber,note:cmd==='consult'?question:byId('instruction').value.trim(),team:byId('askDesk').value});
    if(cmd==='consult'){teamFilter=byId('askDesk').value;byId('askText').value=''}
    if(cmd==='step')teamFilter='All teams';
    remember(active.id);fields();message(active.status==='review'?'Review the evidence, then approve or request a revision.':'');
  }catch(error){stopWatch();message(error.message)}
  finally{busy=false;if(active?.status!=='working')stopWatch();render()}
}
async function watch(){
  if(watching){stopWatch();render();return}
  watching=true;
  async function next(){
    if(!watching)return;
    await command('step',true);
    if(watching&&active?.status==='working')clock=setTimeout(next,replay?1400:750);
  }
  await next();
}
byId('watch').onclick=watch;
byId('stepLive').onclick=()=>command('step');
byId('approve').onclick=()=>command('approve');
byId('submit').onclick=()=>{if(byId('limit').reportValidity())command(active?'revise':'new')};
byId('refresh').onclick=()=>select(scenario);
byId('newCase').onclick=()=>{if(confirm('Start a new case in this browser? Download the current brief first if you need it.')){remember(null);select(scenario)}};
byId('switchMode').onclick=()=>{preferRecording=!replay;select(scenario)};
byId('askTeam').onclick=()=>command('consult');
byId('feedTeam').onchange=e=>{teamFilter=e.target.value;render()};
byId('download').onclick=()=>{
  const lines=['# '+scenarioCatalog[scenario].title,'',replay?'Recorded OpenRouter session':'Live OpenRouter session','', 'Case status: '+active.status,'', 'Operating limit: '+active.limit];
  for(const e of active.events){
    lines.push('','## '+e.team+' → '+recipient[e.action],'',e.task||eventTitle[e.action],'',e.result,'',e.handoff);
    if(e.reason)lines.push('','Why this task? '+e.reason);
    for(const [k,v] of Object.entries(e.evidence))lines.push('- '+k.replaceAll('_',' ')+': '+v);
  }
  const a=node('a','');a.download=scenario+'-brief.md';a.href=URL.createObjectURL(new Blob([lines.join('\n')],{type:'text/markdown'}));a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
};
async function start(){
  if(location.protocol!=='file:'){
    try{const cfg=await api('/api/scenarios');model=cfg.model;online=true}catch{}
  }
  if(!online){
    const box=byId('connection');box.hidden=false;
    const link=node('a','Open the live AI room ↗');link.href=localAddress;
    box.append(node('span','Offline view. Available recordings use saved OpenRouter decisions. For a new run, start the local demo server. '),link);
  }
  for(const [id,c] of Object.entries(scenarioCatalog)){
    const b=node('button',c.title);b.dataset.scenario=id;b.onclick=()=>select(id);byId('library').append(b);
  }
  for(const [team,[initials,role]] of Object.entries(teams)){
    const button=node('button','');button.dataset.team=team;button.type='button';
    const icon=node('span',initials);icon.className='symbol';icon.setAttribute('aria-hidden','true');
    const copy=node('span','');copy.append(node('b',team),node('small',role));button.append(icon,copy);
    button.onclick=()=>{teamFilter=teamFilter===team?'All teams':team;byId('askDesk').value=team;render()};
    byId('teamDesks').append(button);byId('askDesk').append(node('option',team));byId('feedTeam').append(node('option',team));
  }
  await select(scenario);
}
start();
