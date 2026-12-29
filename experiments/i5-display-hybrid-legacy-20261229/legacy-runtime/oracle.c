#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
void legacy_fill(void*,unsigned long,size_t);
void legacy_copy(void*,const void*,size_t);
long legacy_compare(const void*,const void*,size_t);
static unsigned char actual[8192], expected[8192], left[8192], right[8192];
static unsigned long cases[3];
static uint32_t rng=0x19f3a27;
static uint32_t next(void){rng ^= rng<<13; rng ^= rng>>17; rng ^= rng<<5; return rng;}
static void init(void){for(size_t i=0;i<sizeof(actual);i++)actual[i]=expected[i]=(unsigned char)(i*37u+(i>>3));}
static void cp(size_t d,size_t s,size_t n){
 init(); memmove(expected+d,expected+s,n);legacy_copy(actual+d,actual+s,n);
 assert(!memcmp(actual,expected,sizeof(actual)));cases[1]++;
}
static void fill(size_t d,unsigned b,size_t n){
 init();memset(expected+d,b,n);legacy_fill(actual+d,b,n);
 assert(!memcmp(actual,expected,sizeof(actual)));cases[0]++;
}
static int norm(int n){return (n>0)-(n<0);}
static void cmp(size_t a,size_t b,size_t n){
 long r=legacy_compare(left+a,right+b,n);assert(r==norm(memcmp(left+a,right+b,n)));cases[2]++;
}
int main(void){
 for(size_t n=0;n<=96;n++) for(size_t s=0;s<=32;s++) for(size_t d=0;d<=32;d++)cp(d,s,n);
 for(size_t n=0;n<=64;n++)for(unsigned b=0;b<256;b++)fill(n%8,b,n);
 const size_t sizes[]={0,1,3,4,7,8,9,15,16,17,31,32,33,63,64,65,127,128,129,159,160,161,4095,4096,4097};
 for(size_t j=0;j<sizeof sizes/sizeof *sizes;j++)for(size_t s=0;s<32;s++){size_t n=sizes[j];cp(s+33,s,n);cp(s,s+33,n);fill(s,255,n);}
 memset(left,128,sizeof left);memset(right,128,sizeof right);
 for(size_t n=0;n<=96;n++){cmp(0,0,n);for(size_t i=0;i<n;i++){right[i]=127;cmp(0,0,n);right[i]=129;cmp(0,0,n);right[i]=128;}}
 for(size_t i=0;i<8192;i++)left[i]=right[i]=(unsigned char)next();
 for(unsigned j=0;j<4000;j++){size_t n=next()%4098,a=next()%64,b=next()%64;cmp(a,b,n);cp(a,b,n);fill(b,next()%256,n);}
 printf("fill=%lu copy=%lu compare=%lu all passed\n",cases[0],cases[1],cases[2]);
}
