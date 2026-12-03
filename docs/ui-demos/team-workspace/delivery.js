// All messages and estimates in this local walkthrough use invented fixtures.
const $ = id => document.getElementById(id);
const people = {
  business: ['Business', 17, 48],
  science: ['Data Science', 50, 48],
  eta: ['ETA model', 82, 23],
  ack: ['HyperAck model', 82, 73]
};
const scenario = [
  {from:'business', to:'science', edge:'brief', task:'Open the dispatch case', text:'At first dispatch, estimate arrival time and the chance a courier accepts this first offer. Return both answers for order #1042.'},
  {from:'science', to:'eta', edge:'eta', task:'Estimate the trip', text:'Use the kitchen’s current prep estimate and route estimate. How many minutes until delivery?'},
  {from:'science', to:'ack', edge:'ack', task:'Check offer acceptance', text:'While ETA is being estimated, score first-offer acceptance from dispatch-time signals. Exclude final fares and the actual courier response.'},
  {from:'ack', to:'science', edge:'ack', task:'Return acceptance evidence', text:'HyperAck fixture A1 estimates 72% first-offer acceptance from the dispatch snapshot. This is a probability, and the actual response is still unknown.'},
  {from:'eta', to:'science', edge:'eta', task:'Return delivery estimate', text:'ETA fixture E1 estimates 32 minutes to delivery, including 18 minutes of kitchen prep. At 18:00 that gives an arrival estimate of 18:32.'},
  {from:'science', to:'business', edge:'brief', task:'Return the dispatch brief', text:'Estimated arrival is 18:32. First-offer acceptance is 72%. Show the arrival estimate and monitor the courier response.'},
  {from:'business', to:'science', edge:'brief', task:'Update the kitchen report', text:'The restaurant reports an extra eight minutes of prep. Please revise the arrival estimate for this order.'},
  {from:'science', to:'eta', edge:'eta', task:'Reopen the ETA task', text:'Prep has increased from 18 to 26 minutes. Hold the route and other components fixed for this scenario.'},
  {from:'eta', to:'science', edge:'eta', task:'Return the revision', text:'Revised ETA is 40 minutes from first dispatch, or 18:40. This replaces the earlier 18:32 estimate.'},
  {from:'science', to:'business', edge:'brief', task:'Update the dispatch brief', text:'Updated arrival is 18:40. The 72% estimate belongs to the original offer at 18:00. A new offer would require a new acceptance score.'}
];
const [openCase,requestEta,requestAck,ackResult,etaResult,initialBrief,delay,reopen,revisedEta,revisedBrief]=scenario;
const failure={from:'ack',to:'science',edge:'ack',task:'Report missing snapshot',text:'Acceptance scoring stopped. The time-stamped courier availability snapshot is missing. No probability was produced.'};
const partial={from:'science',to:'business',edge:'brief',task:'Deliver partial brief',text:'ETA is 18:32. Acceptance is unknown. Dispatch Operations must supply the original snapshot before the acceptance task can resume.'};
const retry={from:'science',to:'ack',edge:'ack',task:'Retry acceptance task',text:'Dispatch Operations supplied the invented 18:00 snapshot. Retry the same acceptance task against the original offer.'};
const modes=['ackFirst','etaFirst','missing'];
const key='dclab-food-delivery-case-v2';
let n=0,mode=modes[0],outcome=null,selected='business',follow=true,timer=null;
function sequence(){
  const results=mode==='missing'?[etaResult,failure,partial,retry,ackResult]:
    mode==='etaFirst'?[etaResult,ackResult]:[ackResult,etaResult];
  return [openCase,requestEta,requestAck,...results,initialBrief,delay,reopen,revisedEta,revisedBrief];
}
try{
  const data=JSON.parse(localStorage.getItem(key)) || {n:Number(localStorage.getItem('dclab-food-delivery-case-v1'))};
  if(modes.includes(data.mode)) mode=data.mode;
  if(Number.isInteger(data.n) && data.n>=0 && data.n<=sequence().length)n=data.n;
  if(data.outcome && /^((1[89])|(2[0-3])):[0-5][0-9]$/.test(data.outcome.time) &&
      ['Accepted','Declined'].includes(data.outcome.offer) && [initialBrief,revisedBrief].includes(sequence()[n-1]))outcome=data.outcome;
}catch{}
function persist(){try{localStorage.setItem(key,JSON.stringify({mode,n,outcome}))}catch{}}
const label=id=>people[id][0];
const route=e=>label(e.from)+' → '+label(e.to);
const events=()=>sequence().slice(0,n);
function stop(){clearInterval(timer);timer=null}
function atDecision(){return [partial,initialBrief,revisedBrief].includes(sequence()[n-1])}
function advance(){
  if(n>=sequence().length)return;
  n++;
  if(atDecision())stop();
  persist();render();
}
function state(id){
  const done=events(),last=done.at(-1);
  if(id==='business')return outcome?'Outcome recorded':!last?'Ready to brief':atDecision()?'Brief received':'Awaiting brief';
  if(id==='eta'){
    if(done.includes(revisedEta))return 'Revised ETA returned';
    if(done.includes(reopen))return 'Revising ETA';
    if(done.includes(etaResult))return 'Estimate returned';
    return done.includes(requestEta)?'Estimating ETA':'Available';
  }
  if(id==='ack'){
    if(done.includes(ackResult))return 'Score returned';
    if(done.includes(retry))return 'Retrying offer';
    if(done.includes(failure))return 'Blocked';
    return done.includes(requestAck)?'Scoring offer':'Available';
  }
  return last===partial?'Awaiting snapshot':atDecision()?'Brief delivered':last?'Coordinating':'Available';
}
function entry(title,text){
  const row=document.createElement('div');row.className='entry';
  const b=document.createElement('b');b.textContent=title;
  const p=document.createElement('p');p.textContent=text;row.append(b,p);return row;
}
// Visible work reports are derived from delivered handoffs only.
const duties = {
  business: 'Request a dispatch brief, review both estimates and report changes from the restaurant.',
  science: 'Assign two specialist tasks, collect both results and explain them to Business.',
  eta: 'Estimate minutes to arrival and revise the estimate if kitchen prep changes.',
  ack: 'Estimate first-offer acceptance using the original dispatch snapshot.'
};
function renderReport(events){
  const box=$('taskReport');box.replaceChildren();
  const title=document.createElement('h3');title.textContent='Task & work report';box.append(title);
  function line(name,value){
    const row=document.createElement('p'),caption=document.createElement('strong');
    caption.textContent=name+' · ';row.append(caption,value);box.append(row);
  }
  line('Assignment',duties[selected]);
  const delivered=events.map((e,i)=>({e,i})).filter(({e})=>e.from===selected);
  line('Actions taken',delivered.length?delivered.map(({e})=>e.task).join(' · '):'No outgoing action recorded yet.');
  if(delivered.length){
    const {e,i}=delivered[delivered.length-1];
    line('Latest output',e.text);
    const ref=document.createElement('a');ref.href='#handoff-'+(i+1);ref.textContent='View handoff '+(i+1)+' to '+label(e.to);
    line('Record',ref);
  }
  let next='Await the opening brief.';
  if(n>0){
    const future=sequence().slice(n).find(e=>e.from===selected);
    next=future?future.task:'No further task on this case.';
    if(events.at(-1)===initialBrief)next=selected==='business'?'Review the brief. Optionally report a kitchen delay.':'Initial task closed. Await new information.';
  }
  if(events.at(-1)===partial)next=selected==='eta'?'ETA complete.':'Await the original courier snapshot from Dispatch Operations.';
  if(outcome)next='Case closed with a simulated observed outcome.';
  line('Next task',next);
}
function render(){
  const done=sequence().slice(0,n),latest=done.at(-1);
  if(follow && latest)selected=latest.to;
  $('agents').replaceChildren();
  for(const [id,[name,x,y]] of Object.entries(people)){
    const node=document.createElement('button');node.className='node';node.style.left=x+'%';node.style.top=y+'%';
    node.setAttribute('aria-pressed',String(selected===id));
    node.classList.toggle('active',latest?.to===id || (done.includes(requestAck) && !done.includes(etaResult) && id==='eta'));
    const b=document.createElement('b');b.textContent=name;
    const small=document.createElement('small');small.textContent=state(id);
    node.append(b,small);node.onclick=()=>{selected=id;follow=false;render()};$('agents').append(node);
  }
  document.querySelectorAll('path[data-edge]').forEach(path=>{
    path.classList.toggle('on',latest?.edge===path.dataset.edge);
    path.classList.toggle('reverse',latest?.from==='eta'||latest?.from==='ack'||latest?.to==='business');
  });
  $('route').textContent=latest?route(latest):'Business · opening question';
  $('message').textContent=latest?.text || 'Watch the agents split one dispatch question into two tasks and bring the evidence back to Business.';
  $('progress').textContent=n+' handoffs';
  $('play').textContent=timer?'Ⅱ Pause':n===0?'▶ Watch agents':'▶ Resume';
  $('play').disabled=$('step').disabled=atDecision();
  $('paths').disabled=n>3;document.querySelector('input[value="'+mode+'"]').checked=true;
  $('blocker').hidden=latest!==partial;
  $('delay').hidden=latest!==initialBrief || Boolean(outcome);
  $('kitchen').textContent=done.includes(delay)?'26 min · revised from 18':'18 min prep';
  $('eta').textContent=done.includes(revisedEta)?'18:40 · revised':done.includes(delay)?'18:32 · under review':done.includes(etaResult)?'18:32':'Awaiting model';
  $('ack').textContent=done.includes(ackResult)?'72% at dispatch':done.includes(failure)?(done.includes(retry)?'Retry pending':'Blocked · missing snapshot'):'Awaiting model';
  renderBrief(done);
  $('follow').setAttribute('aria-pressed',String(follow));
  $('follow').textContent=follow?'Following handoffs':'Follow handoffs';
  $('inboxTitle').textContent=label(selected);
  const events=done;
  renderReport(events);
  const mine=events.filter(e=>e.from===selected||e.to===selected);
  $('inbox').replaceChildren(...mine.slice().reverse().map(e=>entry(route(e),e.text)));
  if(!mine.length)$('inbox').append(entry(label(selected),selected==='business'?'We need a dispatch brief for order #1042.':'Waiting for the project brief.'));
  $('history').replaceChildren();
  events.slice().reverse().forEach((e,index)=>{const li=document.createElement('li');li.id='handoff-'+(n-index);const name=document.createElement('strong');name.textContent=route(e);const summary=document.createElement('span');summary.textContent=e.task;li.append(name,summary);$('history').append(li)});
  if(!events.length)$('history').textContent='The first handoff starts with Business.';
}
function brief(done){
  const report=done.filter(item=>[initialBrief,partial,revisedBrief].includes(item)).at(-1);
  if(!report)return null;
  const version=done.filter(item=>[partial,initialBrief,revisedBrief].includes(item)).length;
  const underReview=done.includes(delay) && !done.includes(revisedBrief);
  const status=outcome?'Closed':underReview?'Under revision':report===partial?'Partial':'Ready for review';
  let owner='Business reviews the dispatch brief and records the eventual outcome.';
  if(report===partial)owner=done.includes(retry)?'Data Science verifies the retried acceptance result.':'Dispatch Operations supplies the missing 18:00 snapshot.';
  if(underReview)owner='Data Science returns a revised brief after checking the updated ETA.';
  if(outcome)owner='Business recorded the outcome. The case is closed.';
  return {title:'Dispatch brief v'+version+' · '+status,answer:report.text,owner,
    references:done.slice(0,done.indexOf(report)+1)};
}
function observation(){
  if(!outcome)return '';
  const [hour,minute]=outcome.time.split(':').map(Number);
  const prediction=events().includes(revisedBrief)?40:32;
  const difference=(hour-18)*60+minute-prediction;
  const delta=difference===0?'on estimate':Math.abs(difference)+' min '+(difference>0?'later':'earlier')+' than estimated';
  return 'Observed in simulation: delivered at '+outcome.time+' ('+delta+'). First offer: '+outcome.offer.toLowerCase()+'.';
}
function renderBrief(done){
  const report=brief(done);$('briefPanel').hidden=!report;
  if(!report)return;
  $('briefTitle').textContent=report.title;$('answer').textContent=report.answer;
  $('nextOwner').textContent=report.owner;$('sources').replaceChildren();
  report.references.forEach((e,index)=>{
    const li=document.createElement('li'),a=document.createElement('a');
    a.href='#handoff-'+(index+1);a.textContent=route(e)+' · '+e.task;li.append(a);$('sources').append(li);
  });
  $('outcome').hidden=Boolean(outcome)||![initialBrief,revisedBrief].includes(done.at(-1));
  $('observed').textContent=observation();
}
$('download').onclick=()=>{
  const report=brief(events());
  if(!report)return;
  const text=['# Order 1042 — '+report.title,'Invented order and simulated model outputs.',report.answer,report.owner,
    '## Evidence and actions',...report.references.map((e,i)=>(i+1)+'. '+route(e)+' — '+e.task+'\n   '+e.text),observation()].filter(Boolean).join('\n\n');
  const url=URL.createObjectURL(new Blob([text+'\n'],{type:'text/markdown;charset=utf-8'}));
  const link=document.createElement('a');link.href=url;link.download='order-1042-dispatch-brief.md';link.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
};
$('outcome').onsubmit=e=>{
  e.preventDefault();
  if(outcome || ![initialBrief,revisedBrief].includes(events().at(-1)))return;
  outcome={time:$('actual').value,offer:$('accepted').value};persist();render();
};
$('retry').onclick=()=>{if(events().at(-1)===partial){follow=true;advance()}};
$('paths').onchange=e=>{if(n<=3 && modes.includes(e.target.value)){stop();mode=e.target.value;persist();render()}};
$('step').onclick=()=>{stop();advance()};
$('play').onclick=()=>{if(timer){stop();render();return}timer=setInterval(advance,3400);advance()};
$('delay').onclick=()=>{follow=true;advance()};
$('reset').onclick=()=>{stop();n=0;follow=true;selected='business';mode=modes[0];outcome=null;persist();render()};
$('follow').onclick=()=>{follow=!follow;render()};
render();
