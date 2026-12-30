'use strict';
console.log(JSON.stringify((function(){
// Exact Gaussian-integer independent oracle (subset of Q(i)). No runtime solver claims.
const add=(a,b)=>[a[0]+b[0],a[1]+b[1]], mul=(a,b)=>[a[0]*b[0]-a[1]*b[1],a[0]*b[1]+a[1]*b[0]],zero=[0n,0n],one=[1n,0n],eq=(a,b)=>a[0]===b[0]&&a[1]===b[1];
const pm=(a,b)=>{let out=Array.from({length:a.length+b.length-1},()=>zero);for(let i=0;i<a.length;i++)for(let j=0;j<b.length;j++)out[i+j]=add(out[i+j],mul(a[i],b[j])); return out};
const pp=(a,m)=>{let out=[one];for(let i=0;i<m;i++)out=pm(out,a);return out};
const ev=(p,z)=>{let a=zero;for(let i=p.length-1;i>=0;i--)a=add(p[i],mul(z,a));return a};
const power=(a,n)=>{let r=one;while(n--)r=mul(r,a);return r};
const left=a=>a.reduce(mul,one);
const right=a=>a.length?mul(a[0],right(a.slice(1))):one;
let tests=0, weighted=0, distinct=0, omit=0, swap=0, stale=0;
for(let k=0;k<=5;k++)for(let b=-3;b<=3;b++)for(let re=-3;re<=3;re++)for(let im=-3;im<=3;im++){
  const factors=Array.from({length:k},(_,i)=>({p:[[BigInt(b+i),BigInt(i%3-1)],one],m:i+1}));
  const z=[BigInt(re),BigInt(im)];
  let product=[one],sf=[one];
  for(const f of factors){product=pm(product,pp(f.p,f.m));sf=pm(sf,f.p)}
  const vals=factors.map(f=>ev(f.p,z)),ws=factors.map((f,i)=>power(vals[i],f.m));
  const p=ev(product,z),s=ev(sf,z);
  if(!eq(p,left(ws))||!eq(s,left(vals))||!eq(p,right(ws))||!eq(s,right(vals)))throw Error("positive mismatch");
  tests++;if(k>=2){weighted++;if(!eq(p,s))distinct++;if(!eq(p,left(ws.slice(0,-1))))omit++;if(!eq(p,s))swap++;if(!eq(p,left([...ws.slice(0,-1),ws[0]])))stale++}
}
const witness={factors:[{poly:"z+1",m:1},{poly:"z+2",m:2}],z:"1",weighted:"18",sf:"6",omittedLast:"2",staleLast:"4"};
return {tests,weighted,distinct,mutant_rejected:{omit,swap,stale},witness};
})(),null,2));
