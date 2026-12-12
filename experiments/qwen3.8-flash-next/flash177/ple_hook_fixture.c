/* Tiny linked backend stand-in for the native pager integration test.
   This does not implement any inference. It exercises the real LD_PRELOAD
   symbols, socket frames, sparse backing mmap, and gather guard. */
#include "ggml.h"
#include "ggml-backend.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

void ple_prefetch(const struct ggml_tensor *,const int32_t *,size_t)
    __asm__("_Z19llama_prefetch_rowsPK11ggml_tensorPKim");
int fake_gather(struct ggml_tensor *source);
int window_gather(struct ggml_tensor *source, const unsigned char *mapped, int32_t id, int overlap);

#ifdef IW_FIXTURE_BACKEND
static ggml_backend_sched_eval_callback cb;
static void *ctx;

const char *ggml_get_name(const struct ggml_tensor *t) { return t->name; }
void ggml_backend_tensor_get(const struct ggml_tensor *t, void *out, size_t from, size_t n) {
    memcpy(out, (const char *)t->data + from, n);
}
void ggml_backend_sched_set_eval_callback(ggml_backend_sched_t s, ggml_backend_sched_eval_callback c, void *p) {
    (void)s; cb=c; ctx=p;
}
void ple_prefetch(const struct ggml_tensor *t, const int32_t *ids, size_t n) {
    (void)t; (void)ids; (void)n;
    /* The real preload must catch this symbol for the fixture table. */
    exit(75);
}
int fake_gather(struct ggml_tensor *source) {
    struct ggml_tensor gather={.op=GGML_OP_GET_ROWS,.src={source}};
    struct ggml_tensor unrelated={.op=GGML_OP_MUL_MAT_ID};
    if(!cb)return 74;
    if(cb(&unrelated,true,ctx))return 73;
    if(cb(&gather,true,ctx))return 72;
    return 0;
}
int window_gather(struct ggml_tensor *source, const unsigned char *mapped, int32_t id, int overlap) {
    struct ggml_tensor gather={.op=GGML_OP_GET_ROWS,.src={source}};
    if(!cb || !cb(&gather,true,ctx))return 64;
    if(overlap)ple_prefetch(source,&id,1);
    for(int j=0;j<90;j++){
        if(mapped[192+90*id+j]!=(unsigned char)(1+(id+j)%251))return 63;
        if(mapped[192+j]!=(unsigned char)(1+j%251))return 62;
    }
    if(mapped[0]!='H'||mapped[191]!='H')return 61;
    return cb(&gather,false,ctx)?0:60;
}
#else
int main(int argc, char **argv) {
    struct ggml_tensor table={.ne={160,320001536,1,1}};
    memcpy(table.name,"per_layer_token_embd.weight",sizeof("per_layer_token_embd.weight"));
    const int32_t ids[]={2,0,0};
    int fd=atoi(getenv("IW_PLE_MODEL_FD"));
    if(argc>1&&!strncmp(argv[1],"window",6)){
        const unsigned char *mapped=mmap(NULL,192+128*90,PROT_READ,MAP_SHARED,fd,0);
        if(mapped==MAP_FAILED)return 65;
        ggml_backend_sched_set_eval_callback(NULL,NULL,NULL);
        for(int i=0;i<64;i++){
            int32_t batch[]={0,i%2?100:43,0}; /* 43 crosses the first page boundary */
            ple_prefetch(&table,batch,3);
            int rc=window_gather(&table,mapped,batch[1],!strcmp(argv[1],"window-overlap"));
            if(rc)return rc;
        }
        return 0;
    }
    const char *mapped=mmap(NULL,14,PROT_READ,MAP_SHARED|MAP_POPULATE,fd,0);
    if(mapped==MAP_FAILED)return 70;
    ggml_backend_sched_set_eval_callback(NULL,NULL,NULL);
    if(argc<2)ple_prefetch(&table,ids,sizeof(ids)/sizeof(ids[0]));
    int rc=fake_gather(&table);
    if(rc)return rc;
    rc=(memcmp(mapped+2,"aaaa",4)||memcmp(mapped+10,"cccc",4))?71:0;
    munmap((void *)mapped,14);
    return rc;
}
#endif
