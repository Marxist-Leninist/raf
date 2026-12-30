'use strict';
console.log(JSON.stringify((function(){
// Independent exact rational/complex oracle; no external data or library.
const gcd=(a,b)=>{a=a<0n?-a:a;b=b<0n?-b:b;while(b){let t=a%b;a=b;b=t}return a};
const rat=(n,d=1n)=>{if(d===0n)throw Error("zero denominator");if(d<0n){n=-n;d=-d};let g=gcd(n,d);return [n/g,d/g]};
const a=(x,y)=>rat(x[0]*y[1]+y[0]*x[1],x[1]*y[1]);
const n=x=>[-x[0],x[1]],m=(x,y)=>rat(x[0]*y[0],x[1]*y[1]),d=(x,y)=>rat(x[0]*y[1],x[1]*y[0]);
const eq=(x,y)=>x[0]===y[0]&&x[1]===y[1];
const zero=[rat(0n),rat(0n)],one=[rat(1n),rat(0n)];
const ca=(x,y)=>[a(x[0],y[0]),a(x[1],y[1])];
const cm=(x,y)=>[a(m(x[0],y[0]),n(m(x[1],y[1]))),a(m(x[0],y[1]),m(x[1],y[0]))];
const ce=(x,y)=>eq(x[0],y[0])&&eq(x[1],y[1]);
const cd=(x,y)=>{let t=a(m(y[0],y[0]),m(y[1],y[1]));if(t[0]===0n)throw Error("zero lead");const z=cm(x,[y[0],n(y[1])]);return [d(z[0],t),d(z[1],t)]};
const ev=(cs,z)=>cs.reduceRight((s,x)=>ca(x,cm(z,s)),zero);
let checks=0,monicChecks=0,badLead=0,badProduct=0,zeroReject=0;
const leads=[];for(let r=-2;r<=2;r++)for(let i=-2;i<=2;i++)if(r||i)leads.push([rat(BigInt(r),3n),rat(BigInt(i),5n)]);
const points=[zero,one,[rat(-3n,2n),rat(1n,3n)],[rat(4n,3n),rat(-1n,2n)]];
for(const lead of leads)for(let deg=0;deg<=8;deg++){
 const p=Array.from({length:deg},(_,i)=>[rat(BigInt((i*7)%9-4),BigInt(i+2)),rat(BigInt((i*5)%7-3),BigInt(i+3))]);p.push(lead);
 const q=p.map(c=>cd(c,lead));if(!ce(q.at(-1),one))throw Error("not monic");monicChecks++;
 let wrong=q.slice();wrong[0]=ca(wrong[0],one);
 for(const z of points){
   if(!ce(cm(lead,ev(q,z)),ev(p,z)))throw Error("scale parity");
   if(!ce(cm(lead,ev(wrong,z)),ev(p,z)))badProduct++;
   if(!ce(cm(one,ev(q,z)),ev(p,z)))badLead++;
   checks++;
 }
}
try{cd(one,zero)}catch(e){zeroReject++}
return {positive_point_checks:checks,monic_checks:monicChecks,wrong_product_rejected:badProduct,wrong_lead_point_rejections:badLead,zero_lead_rejected:zeroReject};

})(),null,2));
