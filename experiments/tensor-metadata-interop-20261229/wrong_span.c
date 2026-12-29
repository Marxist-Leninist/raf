#include "raf_tensor_meta.h"
#include <limits.h>
#include <stddef.h>
/* Constrained C ABI metadata validation, not a proof of pointer validity or CUDA. */
#define U UINT64_MAX
#define ABI 1
_Static_assert(sizeof(raf_tensor_v1)==15*8,"tensor layout");
_Static_assert(sizeof(raf_allocation_v1)==12*8,"allocation layout");
_Static_assert(sizeof(raf_span_v1)==5*8,"span layout");
static int add(uint64_t a,uint64_t b,uint64_t *out){if(b>U-a)return 0;*out=a+b;return 1;}
static int mul(uint64_t a,uint64_t b,uint64_t *out){if(a && b>U/a)return 0;*out=a*b;return 1;}
static int dev(uint64_t d,uint64_t o,uint64_t c){return (d==0 && o==0 && c==0) || (d==1 && o<256 && c!=0);}
int raf_span(const raf_tensor_v1*t,const raf_allocation_v1*a,raf_span_v1*out){
 if(!t||!a||!out)return RAF_NULL;
 if(t->size!=sizeof(*t)||a->size!=sizeof(*a)||out->size!=sizeof(*out)||t->version!=ABI||a->version!=ABI||out->version!=ABI)return RAF_SCHEMA;
 if(t->dtype!=1 && t->dtype!=2)return RAF_TYPE;
 if(!dev(t->device,t->ordinal,t->context)||!dev(a->device,a->ordinal,a->context)||t->device!=a->device||t->ordinal!=a->ordinal||t->context!=a->context)return RAF_DEVICE;
 if(a->live!=1||!t->allocation||!t->generation||!t->lease||t->allocation!=a->allocation||t->generation!=a->generation||t->lease!=a->lease||t->access!=a->access||(t->access!=1&&t->access!=2))return RAF_OWNERSHIP;
 uint64_t e=t->dtype==1?4:2,w,off,span,start,end,alloc_end;
 if(!t->rows||!t->cols||t->col_bytes!=e||t->row_bytes%e||t->offset%e||!a->base||a->base%e||!a->capacity)return RAF_LAYOUT;
 if(!mul(t->cols,e,&w))return RAF_OVERFLOW;
 if(t->row_bytes<w)return RAF_LAYOUT;
 if(!mul(t->rows-1,t->row_bytes,&off)||!add(off,0,&span)||!add(a->base,a->capacity,&alloc_end)||!add(a->base,t->offset,&start)||!add(start,span,&end))return RAF_OVERFLOW;
 if(start<a->base||end>alloc_end)return RAF_RANGE;
 /* Output is changed only after every validation passed. Caller-owned C metadata storage itself must be valid, disjoint. */
 raf_span_v1 v={sizeof(v),ABI,start,end,span};*out=v;return RAF_OK;
}
static int apart(raf_span_v1 x,raf_span_v1 y){return x.end<=y.start||y.end<=x.start;}
int raf_gemm(const raf_tensor_v1*a,const raf_allocation_v1*aa,const raf_tensor_v1*b,const raf_allocation_v1*bb,const raf_tensor_v1*c,const raf_allocation_v1*cc){
 raf_span_v1 x={sizeof(x),ABI,0,0,0},y=x,z=x;int rc;
 if((rc=raf_span(a,aa,&x))||(rc=raf_span(b,bb,&y))||(rc=raf_span(c,cc,&z)))return rc;
 if(a->access!=1||b->access!=1||c->access!=2)return RAF_OWNERSHIP;
 if(a->rows!=c->rows||a->cols!=b->rows||b->cols!=c->cols)return RAF_SHAPE;
 if(a->dtype!=b->dtype||a->dtype!=c->dtype)return RAF_TYPE;
 if(a->device!=b->device||a->device!=c->device||a->ordinal!=b->ordinal||a->ordinal!=c->ordinal||a->context!=b->context||a->context!=c->context)return RAF_DEVICE;
 if(c->allocation==a->allocation||c->allocation==b->allocation||!apart(x,z)||!apart(y,z))return RAF_ALIAS;
 return RAF_OK;
}
uint64_t raf_abi_size(uint64_t k){return k==0?sizeof(raf_tensor_v1):k==1?sizeof(raf_allocation_v1):k==2?sizeof(raf_span_v1):0;}
uint64_t raf_abi_offset(uint64_t k,uint64_t i){
 const size_t t[]={offsetof(raf_tensor_v1,size),offsetof(raf_tensor_v1,version),offsetof(raf_tensor_v1,rows),offsetof(raf_tensor_v1,cols),offsetof(raf_tensor_v1,row_bytes),offsetof(raf_tensor_v1,col_bytes),offsetof(raf_tensor_v1,offset),offsetof(raf_tensor_v1,dtype),offsetof(raf_tensor_v1,device),offsetof(raf_tensor_v1,ordinal),offsetof(raf_tensor_v1,context),offsetof(raf_tensor_v1,allocation),offsetof(raf_tensor_v1,generation),offsetof(raf_tensor_v1,lease),offsetof(raf_tensor_v1,access)};
 const size_t a[]={offsetof(raf_allocation_v1,size),offsetof(raf_allocation_v1,version),offsetof(raf_allocation_v1,base),offsetof(raf_allocation_v1,capacity),offsetof(raf_allocation_v1,device),offsetof(raf_allocation_v1,ordinal),offsetof(raf_allocation_v1,context),offsetof(raf_allocation_v1,allocation),offsetof(raf_allocation_v1,generation),offsetof(raf_allocation_v1,lease),offsetof(raf_allocation_v1,access),offsetof(raf_allocation_v1,live)};
 const size_t s[]={offsetof(raf_span_v1,size),offsetof(raf_span_v1,version),offsetof(raf_span_v1,start),offsetof(raf_span_v1,end),offsetof(raf_span_v1,byte_span)};
 return k==0&&i<15?t[i]:k==1&&i<12?a[i]:k==2&&i<5?s[i]:U;
}

