#ifndef RAF_TENSOR_META_H
#define RAF_TENSOR_META_H
#include <stdint.h>
#include <stddef.h>
/* Fixed u64 fields, no tensor payload dereference. The trusted allocator/runner
 * must own actual allocation metadata and hold the lease through GPU completion.
 * Device 0=CPU, 1=CUDA. Dtype 1=FP32, 2=FP16. Access 1=read, 2=exclusive write.
 * This checks conservative row-major padded rank2 GEMM only. */
typedef struct {uint64_t size,version,rows,cols,row_bytes,col_bytes,offset,dtype,device,ordinal,context,allocation,generation,lease,access;} raf_tensor_v1;
typedef struct {uint64_t size,version,base,capacity,device,ordinal,context,allocation,generation,lease,access,live;} raf_allocation_v1;
typedef struct {uint64_t size,version,start,end,byte_span;} raf_span_v1;
enum {RAF_OK=0,RAF_NULL=1,RAF_SCHEMA=2,RAF_TYPE=3,RAF_LAYOUT=4,RAF_OVERFLOW=5,RAF_OWNERSHIP=6,RAF_RANGE=7,RAF_ALIAS=8,RAF_SHAPE=9,RAF_DEVICE=10};
int raf_span(const raf_tensor_v1*,const raf_allocation_v1*,raf_span_v1*);
int raf_gemm(const raf_tensor_v1*,const raf_allocation_v1*,const raf_tensor_v1*,const raf_allocation_v1*,const raf_tensor_v1*,const raf_allocation_v1*);
uint64_t raf_abi_size(uint64_t which);
uint64_t raf_abi_offset(uint64_t which,uint64_t field);
#endif

