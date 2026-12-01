// Runs the real page script against an in-memory DOM fixture, without opening a browser.
// All samples are synthetic; the caller supplies an isolated temporary output directory.
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const [templatePath, bundlePath, exportPath] = process.argv.slice(2);
const bundle = JSON.parse(fs.readFileSync(bundlePath, 'utf8'));
const source = fs.readFileSync(templatePath, 'utf8').split('<script>')[1].split('</script>')[0];
const nodes = new Map(), storage = new Map();
let exportedBlob, downloads = 0;
class Element {
  constructor() { this.value=''; this.textContent=''; this.children=[]; this.attributes={}; this.listeners={}; }
  appendChild(node) { this.children.push(node); }
  replaceChildren() { this.children=[]; }
  setAttribute(key,value) { this.attributes[key]=value; }
  addEventListener(name,fn) { this.listeners[name]=fn; }
  getBoundingClientRect() { return {left:0,top:0,width:1000,height:470}; }
  click() { downloads++; }
}
function element(id) { if(!nodes.has(id)) nodes.set(id,new Element()); return nodes.get(id); }
element('patternData').textContent=JSON.stringify(bundle);
element('annotator').value='synthetic_unit_test';
const context = vm.createContext({
  document: {getElementById:element,createElement:()=>new Element(),createElementNS:()=>new Element(),querySelectorAll:()=>[]},
  localStorage: {getItem:key=>storage.get(key)||null,setItem:(key,value)=>storage.set(key,value)},
  Blob, URL:{createObjectURL:blob=>{exportedBlob=blob;return 'blob:unit-test';},revokeObjectURL:()=>{}},
  setTimeout:fn=>fn()
});
vm.runInContext(source,context);
const options=element('label').children.map(option=>option.value);
assert.deepEqual(options,bundle.labels);
// No default classification and no saved labels on initial load.
assert.equal(element('label').value,'');
assert.equal(storage.size,0);
element('export').onclick();
assert.equal(downloads,0);
for(const [i,label] of Object.keys(bundle.label_definitions).entries()) {
  const count=bundle.label_definitions[label].anchor_roles.length;
  const points=count===5?[32,43,56,68,82]:[58,72,85];
  element('label').value=label; element('label').onchange();
  function clickPoint(index) {
    element('chart').listeners.click({clientX:65+(index+.5)*905/96,clientY:120});
  }
  clickPoint(0); // Confirmation buffer cannot be clicked.
  assert.ok(element('anchorInfo').textContent.includes('0/'+count));
  points.forEach(clickPoint);
  assert.ok(element('anchorInfo').textContent.includes(count+'/'+count));
  element('undoAnchor').onclick();
  assert.ok(element('anchorInfo').textContent.includes((count-1)+'/'+count));
  clickPoint(points.at(-1));
  const neckline=element('chart').children.find(node=>node.attributes['stroke-dasharray']);
  assert.ok(neckline);
  if(count===3) assert.equal(neckline.attributes.y1,neckline.attributes.y2);
  element('status').value='breakout_observed'; element('confidence').value='high';
  element('save').onclick();
  assert.ok(element('progress').textContent.includes((i+1)+' / 4'));
}
element('export').onclick();
assert.equal(downloads,1);
(async()=>{
  const answers=JSON.parse(await exportedBlob.text());
  assert.equal(answers.annotations.length,4);
  assert.deepEqual(answers.annotations.map(r=>r.breakout_direction),['down','up','down','up']);
  assert.deepEqual(answers.annotations.map(r=>r.anchor_indices.length),[5,5,3,3]);
  assert.equal(vm.runInContext('Object.keys(readExport(exportData())).length',context),4);
  vm.runInContext("const bad=exportData();bad.annotations[1]={...bad.annotations[1],breakout_direction:'down'};if(validRecord(bad.annotations[1]))throw Error('wrong direction accepted');",context);
  // Start a fresh script context with the same storage to verify resume.
  vm.runInContext(source,vm.createContext({...context,document:context.document,localStorage:context.localStorage}));
  assert.ok(element('progress').textContent.includes('4 / 4'));
  fs.writeFileSync(exportPath,JSON.stringify(answers));
  process.stdout.write('Page-script checks passed: four classes, clicks, undo, neckline, save, export, resume.\n');
})().catch(error=>{process.stderr.write(String(error.stack));process.exitCode=1;});
