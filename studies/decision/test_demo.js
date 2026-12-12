const vm=require('node:vm'),fs=require('node:fs'),assert=require('node:assert/strict');
function elem(){return {style:{},children:[],append(a){this.children.push(a)},setAttribute(){},replaceChildren(){this.children=[]},lastElementChild:{append(){}}}}
const ids={buttons:elem(),bars:elem(),verdict:elem()};
const context={document:{getElementById:i=>ids[i],createElement:elem}};
const src=fs.readFileSync('demo-tr.html','utf8').split('<script>')[1].split('</script>')[0];
vm.createContext(context);vm.runInContext(src,context);
const ex=[[.25,.5],[.5,.625],[.75,.75],[1,.875],[1,1],[1,1],[1,1],[1,1]];
assert.equal(ids.buttons.children.length,8);
ex.forEach((pair,i)=>{assert.deepEqual(Array.from(ids.buttons.children[i].onclick()),pair);assert.equal(ids.bars.children.length,2)});
console.log('8 decision budgets passed');
