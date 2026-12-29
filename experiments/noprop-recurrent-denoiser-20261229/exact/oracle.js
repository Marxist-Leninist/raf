// Exact rational oracle for CE + squared-probability error gradient.
// Probabilities a_i/D, D<=65535, target index t. No floating-point claim.
const MAX=65535n;
let rows=0,cells=0,zero=0,maxAbs=0n,mutNoDot=0,mutNoCE=0,mutWrongTarget=0;
function check(a,t){
 const D=a.reduce((s,x)=>s+x,0n), Q=a.reduce((s,x)=>s+x*x,0n), at=a[t];
 if(D<1n||D>MAX||a.some(x=>x<0n)||t<0||t>=a.length)throw Error("invalid");
 let total=0n;
 for(let i=0;i<a.length;i++){
  const e=i===t?1n:0n, ai=a[i], err=ai-D*e;
  const dot=a.reduce((s,x,j)=>s+x*(x-(j===t?D:0n)),0n);
  const ref=err*D*D+2n*ai*(D*err-dot);
  const fused=D*D*ai-D*D*D*e+2n*ai*(D*ai-D*D*e-Q+D*at);
  if(ref!==fused)throw Error("mismatch");
  total+=fused;
  if((err*D*D+2n*ai*D*err)!==ref)mutNoDot++;
  if((2n*ai*(D*err-dot))!==ref)mutNoCE++;
  if((D*D*(ai-(i===(t+1)%a.length?D:0n))+2n*ai*(D*err-dot))!==ref)mutWrongTarget++;
  const abs=fused<0n?-fused:fused;if(abs>maxAbs)maxAbs=abs;
  if(abs>7n*D**3n)throw Error("bound");
  cells++;
 }
 if(total!==0n)throw Error("mass balance");rows++;zero++;
}
function comps(n,d,a=[]){if(n===1){const q=[...a,BigInt(d)];for(let t=0;t<q.length;t++)check(q,t);return}for(let x=0;x<=d;x++)comps(n-1,d-x,[...a,BigInt(x)])}
for(let n=2;n<=7;n++)for(let d=1;d<=8;d++)comps(n,d);
let st=123456;function rng(n){st=(Math.imul(st,1664525)+1013904223)>>>0;return st%n}
for(let trial=0;trial<1000;trial++){const n=2+rng(30);let left=65535;const a=[];for(let i=0;i<n-1;i++){let x=rng(left+1);a.push(BigInt(x));left-=x}a.push(BigInt(left));check(a,rng(n))}
const result={rows,cells,zero_sum_rows:zero,max_abs_numerator:maxAbs.toString(),safe_limit:(7n*MAX**3n).toString(),mutant_cell_disagreements:{omit_mse_dot:mutNoDot,omit_ce:mutNoCE,wrong_target:mutWrongTarget}};
console.log(JSON.stringify(result,null,2));
