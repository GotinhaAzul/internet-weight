/* Actual b13046 CPU GET_ROWS parity on pinned IQ4_NL rows, not a model run. */
#define _GNU_SOURCE
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

enum { WIDTH=160, PACKED=90, HEADER=192, ALL_ROWS=320001536, SAMPLE=28, BATCH=16, PASSES=12 };
#define TABLE_BYTES ((size_t) ALL_ROWS * PACKED + HEADER)

void ple_prefetch(const struct ggml_tensor *, const int32_t *, size_t)
    __asm__("_Z19llama_prefetch_rowsPK11ggml_tensorPKim");

static void require(int ok, const char *why) {
    if(!ok){fprintf(stderr,"%s\n",why);exit(2);}
}

int main(int argc,char **argv) {
    require(argc==3 || argc==4,"Usage: test_ple_native_parity <b13046 lib directory> <fixture> [no-prefetch]");
    FILE *fixture=fopen(argv[2],"rb");
    require(fixture!=NULL,"Missing authentic row fixture");
    int32_t ids[SAMPLE];
    unsigned char rows[SAMPLE*PACKED];
    require(fread(ids,sizeof(ids),1,fixture)==1 && fread(rows,sizeof(rows),1,fixture)==1 && fgetc(fixture)==EOF,
            "Invalid fixture file");
    fclose(fixture);
    const char *fd_env=getenv("IW_PLE_MODEL_FD");
    require(fd_env!=NULL,"Missing PLE backing file descriptor");
    int fd=atoi(fd_env);
    void *mapped=mmap(NULL,TABLE_BYTES,PROT_READ,MAP_SHARED,fd,0);
    require(mapped!=MAP_FAILED,"Cannot map PLE shard");
    require(ggml_row_size(GGML_TYPE_IQ4_NL,WIDTH)==PACKED,"Wrong native IQ4_NL stride");
    ggml_backend_load_all_from_path(argv[1]);
    ggml_backend_t cpu=ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU,NULL);
    require(cpu!=NULL,"No native CPU backend");
    ggml_backend_reg_t reg=ggml_backend_dev_backend_reg(ggml_backend_get_device(cpu));
    ggml_backend_set_n_threads_t set_threads=(ggml_backend_set_n_threads_t)
        ggml_backend_reg_get_proc_address(reg,"ggml_backend_set_n_threads");
    require(set_threads!=NULL,"No backend thread setter");
    set_threads(cpu,2);

    struct ggml_context *source=ggml_init((struct ggml_init_params){.mem_size=1<<20,.no_alloc=true});
    struct ggml_tensor *large=ggml_new_tensor_2d(source,GGML_TYPE_IQ4_NL,WIDTH,ALL_ROWS);
    ggml_set_name(large,"per_layer_token_embd.weight");
    ggml_backend_buffer_t mapped_buf=ggml_backend_dev_buffer_from_host_ptr(
        ggml_backend_get_device(cpu),mapped,TABLE_BYTES,ggml_nbytes(large));
    require(mapped_buf && ggml_backend_tensor_alloc(mapped_buf,large,(char *)mapped+HEADER)==GGML_STATUS_SUCCESS,
            "Backend could not bind the sparse map without copying");
    struct ggml_context *ctx=ggml_init((struct ggml_init_params){.mem_size=1<<20,.no_alloc=true});
    struct ggml_tensor *compact=ggml_new_tensor_2d(ctx,GGML_TYPE_IQ4_NL,WIDTH,SAMPLE);
    struct ggml_tensor *big_ids=ggml_new_tensor_1d(ctx,GGML_TYPE_I32,BATCH);
    struct ggml_tensor *small_ids=ggml_new_tensor_1d(ctx,GGML_TYPE_I32,BATCH);
    ggml_backend_buffer_t data=ggml_backend_alloc_ctx_tensors(ctx,cpu);
    require(data!=NULL,"Cannot allocate compact fixture tensors");
    ggml_backend_tensor_set(compact,rows,0,sizeof(rows));
    struct ggml_tensor *actual=ggml_get_rows(ctx,large,big_ids);
    struct ggml_tensor *reference=ggml_get_rows(ctx,compact,small_ids);
    struct ggml_cgraph *graph=ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,reference);
    ggml_build_forward_expand(graph,actual);
    ggml_backend_sched_t sched=ggml_backend_sched_new(&cpu,NULL,1,GGML_DEFAULT_GRAPH_SIZE,false,false);
    ggml_backend_sched_set_eval_callback(sched,NULL,NULL);
    require(ggml_backend_sched_alloc_graph(sched,graph),"Cannot allocate CPU parity graph");

    for(int pass=0;pass<PASSES;pass++){
        int32_t input[BATCH], ref[BATCH];
        for(int i=0;i<BATCH;i++){
            int j=(i*5+pass)%BATCH;
            int slot=j<4?j:4+(pass%2)*12+j-4;
            if(i==BATCH-1){input[i]=input[1];ref[i]=ref[1];}
            else{ref[i]=slot;input[i]=ids[slot];}
        }
        if(argc==3)ple_prefetch(large,input,BATCH);
        ggml_backend_tensor_set(big_ids,input,0,sizeof(input));
        ggml_backend_tensor_set(small_ids,ref,0,sizeof(ref));
        require(ggml_backend_sched_graph_compute(sched,graph)==GGML_STATUS_SUCCESS,"GGML parity graph failed");
        float out[WIDTH*BATCH],expected[WIDTH*BATCH];
        ggml_backend_tensor_get(actual,out,0,sizeof(out));
        ggml_backend_tensor_get(reference,expected,0,sizeof(expected));
        require(!memcmp(out,expected,sizeof(out)),"Sparse versus compact row values differ");
        int nonzero=0;
        for(int k=0;k<WIDTH*BATCH;k++){
            require(isfinite(out[k]),"Nonfinite sample");
            nonzero|=out[k]!=0;
        }
        require(nonzero,"All-zero output is not a valid reference");
        require(fwrite(out,sizeof(out),1,stdout)==1,"Cannot record parity vector");
    }
    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(data);
    ggml_backend_buffer_free(mapped_buf);
    ggml_free(ctx);
    ggml_free(source);
    ggml_backend_free(cpu);
    munmap(mapped,TABLE_BYTES);
    return 0;
}
