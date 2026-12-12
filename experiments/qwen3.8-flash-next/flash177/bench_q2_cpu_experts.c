/* Pinned ggml routed CPU expert microbenchmark; uses no checkpoint weights. */
#define _POSIX_C_SOURCE 200809L
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { WIDTH=2560, HIDDEN=640, EXPERTS=512, TOPK=10, BANKS=4, CALLS=36 };

struct bank {
    struct ggml_context *ctx;
    ggml_backend_buffer_t buf;
    struct ggml_cgraph *graph;
    struct ggml_tensor *route, *output;
};

static uint32_t random_u32(uint32_t *state) {
    uint32_t x=*state;
    x^=x<<13; x^=x>>17; x^=x<<5;
    return (*state=x);
}

static void fail(const char *message) {
    fprintf(stderr, "%s\n", message);
    exit(2);
}

static void fill(struct ggml_tensor *t, int salt) {
    float row[WIDTH];
    unsigned char patterns[16][WIDTH];
    size_t bytes=ggml_row_size(GGML_TYPE_Q2_0,t->ne[0]);
    for(int p=0;p<16;p++){
        for(int i=0;i<t->ne[0];i++)
            row[i]=(float)(((i*17 + p*13 + salt*11)%71)-35)*.001f;
        if(ggml_quantize_chunk(GGML_TYPE_Q2_0,row,patterns[p],0,1,t->ne[0],NULL)!=bytes)
            fail("Wrong packed Q2_0 row size");
    }
    unsigned char *dest=t->data;
    for(int e=0;e<t->ne[2];e++)
        for(int r=0;r<t->ne[1];r++)
            memcpy(dest+e*t->nb[2]+r*t->nb[1],patterns[(e+5*r+salt)%16],bytes);
}

static struct bank build(ggml_backend_t cpu, int i) {
    struct ggml_context *ctx=ggml_init((struct ggml_init_params){
        .mem_size=1024*1024, .no_alloc=true});
    if(!ctx)fail("Graph context allocation failed");
    struct ggml_tensor *gate=ggml_new_tensor_3d(ctx,GGML_TYPE_Q2_0,WIDTH,HIDDEN,EXPERTS);
    struct ggml_tensor *up=ggml_new_tensor_3d(ctx,GGML_TYPE_Q2_0,WIDTH,HIDDEN,EXPERTS);
    struct ggml_tensor *down=ggml_new_tensor_3d(ctx,GGML_TYPE_Q2_0,HIDDEN,WIDTH,EXPERTS);
    struct ggml_tensor *activation=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,WIDTH,1);
    struct ggml_tensor *route=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,TOPK,1);
    struct ggml_tensor *g=ggml_mul_mat_id(ctx,gate,activation,route);
    struct ggml_tensor *u=ggml_mul_mat_id(ctx,up,activation,route);
    struct ggml_tensor *y=ggml_mul_mat_id(ctx,down,ggml_mul(ctx,ggml_silu(ctx,g),u),route);
    struct ggml_cgraph *graph=ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,y);
    ggml_backend_buffer_t buf=ggml_backend_alloc_ctx_tensors(ctx,cpu);
    if(!buf || !ggml_backend_buffer_is_host(buf))fail("No host tensor buffer");
    uint64_t bytes=ggml_nbytes(gate)+ggml_nbytes(up)+ggml_nbytes(down);
    if(bytes!=707788800)fail("GGUF core audit layer byte count mismatch");
    fill(gate,3*i+1); fill(up,3*i+2); fill(down,3*i+3);
    float x[WIDTH];
    for(int k=0;k<WIDTH;k++)x[k]=(float)((k*37)%53-26)/53.0f;
    ggml_backend_tensor_set(activation,x,0,sizeof x);
    return (struct bank){ctx,buf,graph,route,y};
}

static double now_ms(void) {
    struct timespec ts;
    if(clock_gettime(CLOCK_MONOTONIC,&ts))fail("Clock failed");
    return ts.tv_sec*1000.0+ts.tv_nsec/1e6;
}

static void call(ggml_backend_t cpu, struct bank b, const int32_t *route) {
    ggml_backend_tensor_set(b.route,route,0,TOPK*sizeof(*route));
    if(ggml_backend_graph_compute(cpu,b.graph)!=GGML_STATUS_SUCCESS)
        fail("Routed CPU graph failed");
}

static void get_result(struct bank b,float *y) {
    ggml_backend_tensor_get(b.output,y,0,sizeof(float)*WIDTH*TOPK);
    for(int i=0;i<WIDTH*TOPK;i++)if(!isfinite(y[i]))fail("Nonfinite expert output");
}

int main(int argc, char **argv) {
    if(argc != 2)fail("Usage: bench_q2_cpu_experts <pinned llama.cpp release directory>");
    ggml_backend_load_all_from_path(argv[1]);
    ggml_backend_t cpu=ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU,NULL);
    if(!cpu)fail("No CPU backend");
    ggml_backend_reg_t reg=ggml_backend_dev_backend_reg(ggml_backend_get_device(cpu));
    ggml_backend_set_n_threads_t set_threads=(ggml_backend_set_n_threads_t)
        ggml_backend_reg_get_proc_address(reg,"ggml_backend_set_n_threads");
    if(!set_threads)fail("Missing CPU thread tuning");
    struct bank b[BANKS];
    for(int j=0;j<BANKS;j++)b[j]=build(cpu,j);
    const int threads[]={1,2,4,8};
    for(size_t k=0;k<sizeof(threads)/sizeof(*threads);k++){
        set_threads(cpu,threads[k]);
        int32_t route[TOPK];
        float y0[WIDTH*TOPK],y1[WIDTH*TOPK];
        for(int slot=0;slot<TOPK;slot++)route[slot]=slot;
        call(cpu,b[0],route); get_result(b[0],y0);
        call(cpu,b[0],route); get_result(b[0],y1);
        if(memcmp(y0,y1,sizeof(y0)))fail("Repeated graph output differs");
        for(int slot=0;slot<TOPK;slot++)route[slot]=slot+1;
        call(cpu,b[0],route); get_result(b[0],y1);
        if(!memcmp(y0,y1,sizeof(y0)))fail("Route did not affect output");
        // Slot 1 in the first route and slot 0 in the second both select expert 1.
        if(memcmp(y0+WIDTH,y1,WIDTH*sizeof(float)))fail("Expert output changed with slot");
        uint32_t seed=0x912dab36;
        for(int step=-5;step<24;step++){
            double start=now_ms();
            for(int j=0;j<CALLS;j++){
                // Odd stride traverses unique IDs modulo 512.
                uint32_t r=random_u32(&seed), s=random_u32(&seed)|1;
                for(int slot=0;slot<TOPK;slot++)route[slot]=(int32_t)((r+slot*s)%EXPERTS);
                call(cpu,b[j%BANKS],route);
            }
            double elapsed=now_ms()-start;
            if(step>=0){
                printf("{\"threads\":%d,\"sample\":%d,\"calls\":%d,\"routed_expert_ms\":%.6f}\n",
                       threads[k],step,CALLS,elapsed);
                fflush(stdout);
            }
        }
    }
    for(int j=0;j<BANKS;j++){
        ggml_backend_buffer_free(b[j].buf); ggml_free(b[j].ctx);
    }
    ggml_backend_free(cpu);
    return 0;
}
