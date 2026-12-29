console.log(JSON.stringify((function(){
// Actual source-level CPU oracle only; not a PTX/device execution.
const F=Math.fround,L=F(1.4426950408889634);
function candidate(logits,target){
 const row=logits.map(F), n=row.length, out=new Array(n).fill(123456.75);
 if(n<1||n>4096)return {status:2,out};
 if(!Number.isInteger(target)||target<0||target>=n)return {status:3,out};
 let m=F(-32);
 for(const z of row){if(!(z>=-32&&z<=32))return {status:4,out};if(z>m)m=z;}
 function e(z){return F(2**F(F(z-m)*L))}
 let s=F(0),s2=F(0),et=F(0);
 for(let j=0;j<n;j++){const x=e(row[j]);if(!(x>0&&x<=F(1.00001)))return {status:5,out};s=F(s+x);s2=F(s2+F(x*x));if(j===target)et=x;}
 if(!(s>=0.5&&s<=4097&&s2>=0&&s2<=4097&&et>0))return {status:5,out};
 const inv=F(1/s),dot=F(F(F(s2*inv)*inv)-F(et*inv));
 if(!(dot>=F(-1.0001)&&dot<=F(1.0001)))return {status:5,out};
 for(let j=0;j<n;j++){const p=F(e(row[j])*inv),r=j===target?F(p-1):p;out[j]=F(r+F(F(2*p)*F(r-dot)));}
 return {status:1,out};
}
function reference(row,t){row=row.map(F);let m=Math.max(...row),p=row.map(x=>Math.exp(x-m));let s=p.reduce((a,b)=>a+b,0);p=p.map(x=>x/s);const r=p.map((x,i)=>x-(i===t?1:0));const dot=p.reduce((s,x,i)=>s+x*r[i],0);return {p,r,dot,g:r.map((x,i)=>x+2*p[i]*(x-dot))}}
function loss(row,t){let m=Math.max(...row),e=row.map(x=>Math.exp(x-m)),s=e.reduce((a,b)=>a+b,0),p=e.map(x=>x/s);return Math.log(s)+m-row[t]+p.reduce((a,x,i)=>a+(x-(i===t?1:0))**2,0)}
let state=0x51ca719e;
function random(){state^=state<<13;state^=state>>>17;state^=state<<5;return (state>>>0)/4294967296}
let rows=0,cells=0,maxAbs=0,maxScaled=0,maxSum=0,fd=0,fdMax=0,wrong={omitDot:0,omitCe:0,wrongTarget:0},worst=null;
function check(row,t,finiteDiff=false){const c=candidate(row,t),r=reference(row,t);if(c.status!==1)throw Error("valid rejected");rows++;cells+=row.length;let sum=0;for(let i=0;i<row.length;i++){const a=c.out[i],b=r.g[i],d=Math.abs(a-b);if(!Number.isFinite(a))throw Error("nonfinite");if(d>maxAbs){maxAbs=d;worst={n:row.length,t,i,a,b}}maxScaled=Math.max(maxScaled,d/(1+Math.abs(b)));sum+=a;const n1=r.r[i]+2*r.p[i]*r.r[i],n2=2*r.p[i]*(r.r[i]-r.dot);if(Math.abs(n1-b)>1e-7)wrong.omitDot++;if(Math.abs(n2-b)>1e-7)wrong.omitCe++;if(row.length>1){const tw=(t+1)%row.length;const d2=r.p[i]-(i===tw?1:0);const dw=r.p.reduce((s,x,j)=>s+x*(x-(j===tw?1:0)),0);if(Math.abs(d2+2*r.p[i]*(d2-dw)-b)>1e-7)wrong.wrongTarget++;}if(finiteDiff){let z=row.map(F);const old=z[i],eps=1e-5;z[i]=old+eps;const u=loss(z,t);z[i]=old-eps;const v=loss(z,t);fd++;fdMax=Math.max(fdMax,Math.abs((u-v)/(2*eps)-b));}}maxSum=Math.max(maxSum,Math.abs(sum));}
for(const n of [1,2,3,4,7,16,31,64,127,256,511,1024,2048,4096]){
 for(const t of [0,n-1,Math.floor(n/2)]){
  check(new Array(n).fill(0),t,n<=16);
  check(Array.from({length:n},(_,i)=>i===0?32:-32),t,n<=16);
  check(Array.from({length:n},(_,i)=>i===n-1?32:-32),t,n<=16);
  check(Array.from({length:n},(_,i)=>i%2?32:-32),t,n<=16);
  check(Array.from({length:n},(_,i)=>F((i%17)*0.00001)),t,n<=16);
 }
}
// Avoid O(n^2) wrong target oracle for large random rows by modest count.
for(let k=0;k<320;k++){const n=[1,2,3,8,16,31,128,1024][k%8];const row=Array.from({length:n},()=>F((random()*2-1)*(k%3===0?32:k%3===1?2:0.0001)));check(row,Math.floor(random()*n),k<64&&n<=31)}
let bad=0;
for(const [row,t,st] of [[[],0,2],[new Array(4097).fill(0),0,2],[[0],1,3],[[0],-1,3],[[0],0.5,3],[[NaN,0],0,4],[[0,Infinity],0,4],[[-Infinity,0],0,4],[[32.00001,0],0,4],[[-32.00001,0],0,4],[[1e40,0],0,4]]){const c=candidate(row,t);if(c.status!==st||c.out.some(x=>x!==123456.75))throw Error("invalid control failed");bad++}
if(maxAbs>2e-4||maxSum>2e-4||fdMax>1e-7)throw Error("numeric gate failed");
return {rows,cells,maxAbs,maxScaled,maxSum,fd,fdMax,invalidNoWrite:bad,wrong,worst,scope:"JS CPU surrogate F32 RN + host Math.pow then Math.fround approximation, not NVIDIA EX2 observation, neither PTX compilation nor training speed"};

})(),null,2));
