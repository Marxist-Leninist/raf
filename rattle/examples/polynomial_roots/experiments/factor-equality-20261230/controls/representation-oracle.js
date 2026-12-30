'use strict';
console.log(JSON.stringify((function(){
// Exact independent representation-vs-evaluation controls, not native test inputs.
const nat=xs=>xs.reduceRight((a,x)=>(a<<64n)+BigInt(x),0n);
const r=(neg,v,d)=>({neg,v,d});
const q=x=>[(x.neg?-1n:1n)*nat(x.v),nat(x.d)];
const eqQ=(a,b)=>a[0]*b[1]===b[0]*a[1];
const add=(a,b)=>[a[0]*b[1]+b[0]*a[1],a[1]*b[1]];
const mul=(a,b)=>[a[0]*b[0],a[1]*b[1]];
const neg=a=>[-a[0],a[1]];
const cq=x=>[q(x.re),q(x.im)];
const cm=(a,b)=>[add(mul(a[0],b[0]),neg(mul(a[1],b[1]))),add(mul(a[0],b[1]),mul(a[1],b[0]))];
const ca=(a,b)=>[add(a[0],b[0]),add(a[1],b[1])];
const ev=(p,z)=>p.reduceRight((a,x)=>ca(cq(x),cm(a,z)),[[0n,1n],[0n,1n]]);
const eqC=(a,b)=>eqQ(a[0],b[0])&&eqQ(a[1],b[1]);
const zero=r(false,[],["1"]),one=r(false,["1"],["1"]);
const g=(re,im=zero)=>({re,im});
const base=[g(r(false,["2"],["1"])),g(one)];
const zs=[[[0n,1n],[0n,1n]],[[1n,1n],[0n,1n]],[[1n,2n],[-2n,3n]],[[7n,1n],[1n,1n]]];
const clone=x=>JSON.parse(JSON.stringify(x));
const cases=[["identical",clone(base),true],["different coefficient",[g(r(false,["3"],["1"])),g(one)],false],["shorter",[g(r(false,["2"],["1"]))],false],["sign",[g(r(true,["2"],["1"])),g(one)],false],["denominator",[g(r(false,["2"],["3"])),g(one)],false],["imaginary",[g(r(false,["2"],["1"]),one),g(one)],false],["extra leading coefficient",[...base,g(one)],false],["two-limb",[g(r(false,["2","1"],["1"])),g(one)],false],["leading zero append",[...base,g(zero)],false],["non-reduced equal value",[g(r(false,["4"],["2"])),g(one)],false]];
let results=cases.map(([name,p,want])=>{let raw=JSON.stringify(p)===JSON.stringify(base),same=zs.every(z=>eqC(ev(base,z),ev(p,z)));if(raw!==want||raw&&!same)throw Error(name);return {name,raw_equal:raw,equal_on_four_points:same}});
return {results,checks:results.length,point_checks:results.length*zs.length,scope:"one-way structural equality; equal values need not imply equal representation"};

})(),null,2));
