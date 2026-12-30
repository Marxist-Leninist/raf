'use strict';
console.log(JSON.stringify((function(){
// Independent oracle: architectural bit extraction + per-byte visited addresses,
// versus candidate's division and interval arithmetic. A64 model wraps at 64 bits.
const LIM=1n<<64n, MASK=LIM-1n;
function decode(word){const fixed=word&0x3fc00000;if(fixed!==0x39000000&&fixed!==0x39400000)return null;return {width:1n<<BigInt(word>>>30),imm:BigInt((word>>>10)&4095),rn:(word>>>5)&31,load:fixed===0x39400000}}
function encode(size,op,imm,rn,rt){return ((size<<30)|(op?0x39400000:0x39000000)|(imm<<10)|(rn<<5)|rt)>>>0}
function oracle(w,b,s,l){let d=decode(w);if(!d||d.rn===31&&b%16n!==0n||b<s||s+l>LIM)return null;let natural=b+d.imm*d.width,addr=natural&MASK;let positions=[];for(let i=0n;i<d.width;i++){let v=(addr+i)&MASK;if(v!==natural+i||v<s||v>=s+l)return null;positions.push(v)}
return {addr,positions,width:d.width}}
function candidate(w,b,s,l,{ignoreSP=false,ignoreLast=false,wrapEnd=false,unscaled=false}={}){
 const x=BigInt(w),op=(x/4194304n)%256n,rn=(x/32n)%32n,imm=(x/1024n)%4096n,sz=x/1073741824n,bytes=sz===0n?1n:sz===1n?2n:sz===2n?4n:8n;
 if(op!==228n&&op!==229n)return null;if(!ignoreSP&&rn===31n&&b%16n!==0n)return null;if(b<s)return null;
 let end=s+l;if(!wrapEnd&&end>LIM)return null;
 let addr=b+imm*(unscaled?1n:bytes);
 if(addr+(ignoreLast?0n:bytes)>end)return null;
 return addr&MASK;
}
const equal=(a,b)=>a===b;
let cases=0,admits=0,rejects=0,byteChecks=0,guards={ignoreSP:0,ignoreLast:0,wrapEnd:0,unscaled:0};
function test(w,b,s,l){if(b<0n||b>=LIM||s<0n||s>=LIM||l<0n||l>=LIM)throw Error("bad fixture");const o=oracle(w,b,s,l),want=o?o.addr:null,got=candidate(w,b,s,l);if(!equal(want,got))throw Error(`parity ${w} ${b} ${s} ${l}`);cases++;if(o){admits++;const v=0x89abcdef01234567n;let mem=new Map([[o.addr-1n,0x5an],[o.addr+o.width,0xa5n]]);for(let i=0n;i<o.width;i++){mem.set(o.positions[Number(i)],(v>>(8n*i))&255n);byteChecks++}let load=0n;for(let i=o.width;i>0n;i--)load=256n*load+mem.get(o.positions[Number(i-1n)]);if(load!==(v&((1n<<(8n*o.width))-1n))||mem.get(o.addr-1n)!==0x5an||mem.get(o.addr+o.width)!==0xa5n)throw Error("little endian");}else rejects++;
 for(const k of Object.keys(guards)){const mutant=candidate(w,b,s,l,{[k]:true});if(mutant!==want)guards[k]++}
}
for(let size=0;size<4;size++)for(let op=0;op<2;op++)for(let imm=0;imm<4096;imm++){
 const width=1n<<BigInt(size),offset=BigInt(imm)*width,rn=imm%32,word=encode(size,op,imm,rn,(imm*7)%32);
 const base=4096n;
 test(word,base,base,offset+width);test(word,base,base,offset+width-1n);
 // All addresses fit exactly at 2^64 except cases with required SP alignment.
 let edge=LIM-offset-width;if(edge>=0n&&edge<LIM)test(word,edge,edge,offset+width);
}
for(let size=0;size<4;size++)for(let op=0;op<2;op++)for(let rn=0;rn<32;rn++){
 const word=encode(size,op,0,rn,0),width=1n<<BigInt(size);
 test(word,1001n,1000n,16n);test(word,LIM-1n,LIM-1n,width);
 test(word,999n,1000n,100n);test(word,1000n,1000n,0n);
}
for(const word of [0xd503201f,0xf8500041,0xf80ff041,0x00000000,0xffffffff,0xb9800000])test(word>>>0,4096n,4096n,4096n);
return {cases,admits,rejects,byteChecks,mutant_differences:guards};
})(),null,2));
