// Optional Node.js regression checks of the actual inline dashboard logic.
// This is a logic test with a minimal DOM stand-in, not a browser rendering test.
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const test = require('node:test');
const assert = require('node:assert/strict');

const html = fs.readFileSync(path.join(__dirname, '..', 'web', 'dashboard.html'), 'utf8');
const script = html.split('<script>')[1].split('</script>')[0];
function section(from, to) {
  const start = script.indexOf(from);
  const end = script.indexOf(to, start + from.length);
  assert.ok(start >= 0 && end > start);
  return script.slice(start, end);
}

test('complete dashboard script has valid JavaScript syntax', () => {
  assert.doesNotThrow(() => new vm.Script(script));
});

function getFlowHarness() {
  const events = [];
  const context = vm.createContext({events, performance:{now:()=>100}});
  const declarations = `
    let flowStreamId = null, lastFlowSequence = 0, flowPaused = false;
    const MAX_FLOW_EVENTS_PER_POLL = 72;
    const flowWorkers = [{workerId:"W1"},{workerId:"W2"},{workerId:"W3"},{workerId:"W4"}];
    function clearFlowParticles(){ events.push("clear"); }
    function spawnClientParticle(){ events.push("request"); }
    function spawnBranchParticle(worker, success){ events.push(worker.workerId+":"+success); }
    function spawnDropParticle(){ events.push("failed"); }
  `;
  vm.runInContext(declarations + section('    function consumeFlowEvents(d) {','    function animateFlow(ts) {'),context);
  return {events, send(d){context.d=d;vm.runInContext('consumeFlowEvents(d)',context);}, pause(v){context.v=v;vm.runInContext('flowPaused=v',context);}};
}
function snapshot(events,stream='test') {
  return {flow_stream_id:stream,flow_sequence:events.length ? events[events.length-1].sequence : 0,flow_events:events};
}

test('activity comes only from new coordinator events; retry destinations are exact', () => {
  const h=getFlowHarness();
  h.send(snapshot([])); h.events.length=0;
  h.send(snapshot([])); assert.deepEqual(h.events,[]);
  const events=[
    {sequence:1,kind:'request_started'},
    {sequence:2,kind:'attempt_completed',worker_id:'W1',success:false},
    {sequence:3,kind:'attempt_completed',worker_id:'W4',success:true},
  ];
  h.send(snapshot(events));
  assert.deepEqual(h.events,['request','W1:false','W4:true']);
  h.send(snapshot(events)); // Polls return an overlapping event window.
  assert.deepEqual(h.events,['request','W1:false','W4:true']);
  events.push({sequence:4,kind:'request_started'},{sequence:5,kind:'request_failed',status:503});
  h.send(snapshot(events)); assert.deepEqual(h.events,['request','W1:false','W4:true','request','failed']);
});

test('initial history, reset streams and paused traffic do not replay old requests', () => {
  const h=getFlowHarness();
  const events=[{sequence:1,kind:'request_started'}];
  h.send(snapshot(events)); assert.deepEqual(h.events,['clear']);
  h.pause(true);events.push({sequence:2,kind:'request_started'});
  h.send(snapshot(events));h.pause(false);h.send(snapshot(events));
  assert.deepEqual(h.events,['clear']);
  events.push({sequence:3,kind:'attempt_completed',worker_id:'W3',success:true});
  h.send(snapshot(events));assert.deepEqual(h.events,['clear','W3:true']);
  h.send(snapshot([],'after-reset'));assert.deepEqual(h.events,['clear','W3:true','clear']);
  h.send(snapshot([{sequence:1,kind:'request_started'}],'after-reset'));
  assert.deepEqual(h.events,['clear','W3:true','clear','request']);
});

test('large event windows remain bounded without replaying the sampled-out events', () => {
  const h=getFlowHarness();
  h.send(snapshot([]));h.events.length=0;
  const events=Array.from({length:200},(_,i)=>({sequence:i+1,kind:'request_started'}));
  h.send(snapshot(events));assert.equal(h.events.length,72);
  h.send(snapshot(events));assert.equal(h.events.length,72);
});

function fakeElement(){
  return {children:[], style:{}, textContent:'', className:'',
    append(...items){this.children.push(...items);},
    replaceChildren(...items){this.children=items;}};
}

test('load distribution text reflects actual routing mode and worker availability', () => {
  const nodes={distList:fakeElement(),routingNote:fakeElement()};
  const context=vm.createContext({nodes,document:{createElement:fakeElement},$:id=>nodes[id],makeChip:fakeElement});
  vm.runInContext(section('    function renderDistribution(d) {','    function renderEvents(events) {'),context);
  function show(routing,workers) {
    context.d={routing,workers};
    vm.runInContext('renderDistribution(d)',context);
    return nodes.routingNote.textContent;
  }
  const workers=[1,2,3,4].map(i=>({worker_id:'W'+i,replica:i,healthy:true,process_running:true,requests_served:0,delay:0}));
  assert.match(show('round-robin',workers),/round-robin order/);
  assert.doesNotMatch(show('round-robin',workers),/randomly distributed/);
  assert.match(show('random',workers),/randomly distributed/);
  workers.forEach(w=>w.healthy=false);
  assert.match(show('random',workers),/HTTP 503/);
  workers[0].healthy=true;
  assert.match(show('round-robin',workers),/Only W1/);
});

test('concurrent real events on the same route are staggered for visible playback', () => {
  const context=vm.createContext({});
  vm.runInContext(`
    let flowClientPath={},flowParticlesGroup={append(){}};
    const flowClientParticles=[],flowBranchParticles=[];
    const worker={color:'#2dd4bf'};
    function svgEl(tag,attrs){return {attrs};}
  `+section('    function spawnBranchParticle(target, success) {','    function spawnDropParticle() {'),context);
  vm.runInContext('for(let i=0;i<12;i++) spawnClientParticle(); for(let i=0;i<3;i++) spawnBranchParticle(worker,true);',context);
  assert.equal(vm.runInContext('new Set(flowClientParticles.map(p=>p.t)).size',context),12);
  assert.equal(vm.runInContext('new Set(flowBranchParticles.map(p=>p.t)).size',context),3);
  assert.equal(vm.runInContext('flowClientParticles.filter(p=>p.el.attrs.visibility==="hidden").length',context),11);
});
