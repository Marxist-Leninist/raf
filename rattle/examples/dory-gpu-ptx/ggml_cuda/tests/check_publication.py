#!/usr/bin/env python3
"""Exercise the real RAF CUDA host hook against a deliberately delayed driver.
This is a host-publication/concurrency test. It does not emulate GPU arithmetic.
"""
import argparse, json, os, pathlib, subprocess, tempfile
ap=argparse.ArgumentParser()
ap.add_argument("source",type=pathlib.Path)
ap.add_argument("--out",required=True,type=pathlib.Path)
a=ap.parse_args()
a.out.mkdir(parents=True,exist_ok=True)
common=r'''#pragma once
#include <cstdint>
#define GGML_UNUSED(x) (void)(x)
#define QK_K 256
#define QK8_0 32
#define cudaSuccess 0
typedef void * cudaStream_t;
enum cudaStreamCaptureStatus { cudaStreamCaptureStatusNone=0, cudaStreamCaptureStatusActive=1 };
struct ggml_backend_cuda_context {};
enum ggml_type { GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_OTHER };
struct ggml_cuda_mm_fusion_args_device { void *x_bias=nullptr; void *gate=nullptr; void *gate_bias=nullptr; void *x_scale=nullptr; void *gate_scale=nullptr; };
int cudaStreamIsCapturing(cudaStream_t,cudaStreamCaptureStatus *);
'''
cuda=r'''#pragma once
#define CUDAAPI
#define CUDA_SUCCESS 0
typedef int CUresult;
typedef void * CUcontext;
typedef void * CUmodule;
typedef void * CUfunction;
typedef void * CUstream;
enum CUjit_option { CU_JIT_OPTIMIZATION_LEVEL=7 };
'''
driver=r'''#include "cuda.h"
#include <atomic>
#include <thread>
#include <chrono>
static std::atomic<bool> entered{false}, released{false};
static std::atomic<int> null_launches{0}, launches{0}, loads{0}, queries{0};
extern "C" {
int mock_entered() { return entered.load(); }
void mock_release() { released=true; }
int mock_null_launches() { return null_launches.load(); }
int mock_launches() { return launches.load(); }
int mock_loads() { return loads.load(); }
CUresult cuCtxGetCurrent(CUcontext *p) { *p=reinterpret_cast<void *>(0x111); return 0; }
CUresult cuModuleLoadDataEx(CUmodule *m,const void *,unsigned int,CUjit_option *,void **) {
  ++loads; entered=true;
  while(!released.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  *m=reinterpret_cast<void *>(0x222); return 0;
}
CUresult cuModuleGetFunction(CUfunction *f,CUmodule,const char *) {
  *f=reinterpret_cast<void *>(static_cast<uintptr_t>(0x1000+(++queries))); return 0;
}
CUresult cuLaunchKernel(CUfunction f,unsigned int,unsigned int,unsigned int,
 unsigned int,unsigned int,unsigned int,unsigned int,CUstream,void **,void **) {
 if(!f) { ++null_launches; return 400; }
 ++launches; return 0;
}
}
'''
main=r'''#include "raf-mmvq.cuh"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <thread>
#include <vector>
int cudaStreamIsCapturing(cudaStream_t s,cudaStreamCaptureStatus *c) {
 *c=s?cudaStreamCaptureStatusActive:cudaStreamCaptureStatusNone; return 0;
}
int main() {
 void *h=dlopen("libcuda.so.1",RTLD_NOW|RTLD_LOCAL);
 if(!h) { std::fprintf(stderr,"%s\n",dlerror()); return 10; }
 auto entered=(int(*)())dlsym(h,"mock_entered");
 auto release=(void(*)())dlsym(h,"mock_release");
 auto nulls=(int(*)())dlsym(h,"mock_null_launches");
 auto launches=(int(*)())dlsym(h,"mock_launches");
 auto loads=(int(*)())dlsym(h,"mock_loads");
 ggml_backend_cuda_context ctx;
 ggml_cuda_mm_fusion_args_device fusion;
 unsigned char weights[4]{},activations[4]{};
 float output[4]{};
 auto run=[&](bool capture,ggml_type type=GGML_TYPE_Q6_K,int cols=3072,int rows=3072,int ncols_dst=1,int stride=12) {
   return ggml_cuda_raf_mmvq_try_launch(ctx,weights,type,activations,output,
     cols,rows,ncols_dst,stride,1,1,1,1,1,nullptr,fusion,capture?reinterpret_cast<void *>(1):nullptr);
 };
 bool before_prepare=run(true);
 std::thread loader([]{ggml_cuda_raf_mmvq_prepare();});
 auto until=std::chrono::steady_clock::now()+std::chrono::seconds(5);
 while(!entered() && std::chrono::steady_clock::now()<until) std::this_thread::yield();
 if(!entered()) { release(); loader.join(); return 11; }
 bool during=run(true);
 int premature=nulls();
 release();loader.join();
 bool normal=run(false), captured=run(true);
 bool unsupported=run(false,GGML_TYPE_OTHER);
 bool noncontiguous=run(false,GGML_TYPE_Q6_K,3072,3072,1,13);
 bool batched=run(false,GGML_TYPE_Q6_K,3072,3072,2);
 std::atomic<int> failures{0};
 std::vector<std::thread> threads;
 for(int t=0;t<8;++t)threads.emplace_back([&,t]{for(int i=0;i<1000;++i)if(!run(t%2))++failures;});
 for(auto &t:threads)t.join();
 bool ok=!before_prepare&&!during&&!premature&&normal&&captured&&!unsupported&&!noncontiguous&&!batched&&failures==0&&loads()==1&&nulls()==0;
 std::printf("{\"passed\":%s,\"before_prepare\":%s,\"during_initialization\":%s,\"premature_null_function_launches\":%d,\"normal\":%s,\"capture_after_prepare\":%s,\"unsupported\":%s,\"noncontiguous\":%s,\"batched\":%s,\"concurrent_failures\":%d,\"module_loads\":%d,\"successful_launches\":%d}\n",
 ok?"true":"false",before_prepare?"true":"false",during?"true":"false",premature,normal?"true":"false",captured?"true":"false",unsupported?"true":"false",noncontiguous?"true":"false",batched?"true":"false",failures.load(),loads(),launches());
 return ok?0:1;
}
'''
for name,text in [("common.cuh",common),("cuda.h",cuda),("mock_driver.cc",driver),("main.cc",main)]:
 (a.out/name).write_text(text)
for n in ["raf-mmvq.cu","raf-mmvq.cuh","raf-mmvq-ptx.cuh"]:
 (a.out/n).write_bytes((a.source/n).read_bytes())
commands=[
 ["g++","-std=c++17","-O2","-shared","-fPIC","-pthread","mock_driver.cc","-o","libcuda.so.1"],
 ["g++","-std=c++17","-O2","-Wall","-Wextra","-Werror","-pthread","-I.","-x","c++","raf-mmvq.cu","main.cc","-ldl","-o","publication_test"]]
for command in commands:
 p=subprocess.run(command,cwd=a.out,capture_output=True,text=True)
 (a.out/("build-"+str(commands.index(command))+".log")).write_text(p.stdout+p.stderr)
 if p.returncode:print(p.stderr);raise SystemExit(p.returncode)
env=os.environ.copy();env["LD_LIBRARY_PATH"]=str(a.out.resolve());env["GGML_CUDA_RAF_MMVQ"]="1";env["GGML_CUDA_RAF_MMVQ_MODE"]="1row";env["GGML_CUDA_RAF_MMVQ_LOG"]="0"
p=subprocess.run(["./publication_test"],cwd=a.out,env=env,capture_output=True,text=True,timeout=20)
(a.out/"stdout.json").write_text(p.stdout);(a.out/"stderr.log").write_text(p.stderr)
print(p.stdout.strip())
raise SystemExit(p.returncode)
