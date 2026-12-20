/* Exact MoE page supply for pinned llama.cpp b13554, Linux CPU, one slot.
 * Uses the same native scheduler split boundary as the Flash-Next experiment. */
#define _GNU_SOURCE
#include "ggml.h"
#include "ggml-backend.h"
#include <dlfcn.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

static int control = -1;
static bool ready[64];
static const struct ggml_tensor *routes[64];
static struct stat weight;
static void *base;
static size_t bytes;
static void fail(const char *why) {
    fprintf(stderr,"IW_NANO_REFUSED %s\n",why);
    _exit(86);
}
static bool our_fd(int fd) {
    const char *model = getenv("IW_NANO_MODEL_FD");
    struct stat got;
    if (!model || fd < 0) return false;
    if (!weight.st_ino && fstat(atoi(model),&weight)) fail("weight memfd unavailable");
    return fstat(fd,&got)==0 && got.st_dev==weight.st_dev && got.st_ino==weight.st_ino;
}
static void *map_model(void *p,size_t n,int prot,int flags,int fd,off64_t off,bool wide) {
    bool ours=our_fd(fd);
    if (ours) flags &= ~MAP_POPULATE;
    void *r;
    if (wide) {
        void *(*fn)(void*,size_t,int,int,int,off64_t)=dlsym(RTLD_NEXT,"mmap64");
        if (!fn) fail("mmap64");
        r=fn(p,n,prot,flags,fd,off);
    } else {
        void *(*fn)(void*,size_t,int,int,int,off_t)=dlsym(RTLD_NEXT,"mmap");
        if (!fn) fail("mmap");
        r=fn(p,n,prot,flags,fd,(off_t)off);
    }
    if (ours && r!=MAP_FAILED) {
        if (off || n!=(size_t)weight.st_size || base) fail("unexpected model mapping");
        base=r;bytes=n;
        if(madvise(r,n,MADV_RANDOM)) fail("madvise");
        fprintf(stderr,"IW_NANO_MAP %zu\n",n);
    }
    return r;
}
void *mmap(void *p,size_t n,int prot,int flags,int fd,off_t off){return map_model(p,n,prot,flags,fd,off,false);}
void *mmap64(void *p,size_t n,int prot,int flags,int fd,off64_t off){return map_model(p,n,prot,flags,fd,off,true);}
int posix_madvise(void *p,size_t n,int advice) {
    if (advice==POSIX_MADV_WILLNEED && base && (uintptr_t)p >= (uintptr_t)base && (uintptr_t)p-(uintptr_t)base<bytes) return 0;
    int (*fn)(void*,size_t,int)=dlsym(RTLD_NEXT,"posix_madvise");
    if(!fn) fail("posix_madvise");
    return fn(p,n,advice);
}
static void transfer(int l,uint32_t rows,uint8_t ids[64]) {
    uint8_t msg[72];
    uint32_t layer=l;
    memcpy(msg,&layer,4); memcpy(msg+4,&rows,4); memcpy(msg+8,ids,64);
    for (size_t i=0;i<sizeof msg;) {
        ssize_t n=send(control,msg+i,sizeof msg-i,MSG_NOSIGNAL);
        if(n<0 && errno==EINTR) continue;
        if(n<=0) fail("controller write");
        i+=(size_t)n;
    }
    char ack; ssize_t n;
    do n=recv(control,&ack,1,0); while(n<0 && errno==EINTR);
    if(n!=1 || ack!='Y') fail("exact expert bytes unavailable");
}
static bool eval(struct ggml_tensor *t,bool ask,void *ctx) {
    (void)ctx;
    int l=-1,end=0;
    const char *n=ggml_get_name(t);
    if(t->type==GGML_TYPE_I32 && sscanf(n,"ffn_moe_topk-%d%n",&l,&end)==1 && !n[end]) {
        if(l<0 || l>=64 || t->ne[0]!=10 || t->ne[1]<1 || t->ne[1]>32 ||
           t->ne[2]!=1 || t->ne[3]!=1 || t->nb[0]!=4) fail("unexpected route tensor");
        if(ask) return true;
        uint8_t ids[64]={0};
        for(int r=0;r<t->ne[1];r++) {
            int32_t row[10];
            ggml_backend_tensor_get(t,row,r*t->nb[1],sizeof row);
            for(size_t i=0;i<10;i++) {
                if(row[i]<0 || row[i]>=512) fail("expert ID out of bounds");
                for(size_t j=0;j<i;j++) if(row[i]==row[j]) fail("duplicate expert ID");
                ids[row[i]/8] |= 1u << (row[i]%8);
            }
        }
        transfer(l,t->ne[1],ids); ready[l]=true; routes[l]=t;
        return true;
    }
    if(ask && t->op==GGML_OP_MUL_MAT_ID && t->src[0]) {
        const char *w=ggml_get_name(t->src[0]);
        const struct ggml_tensor *ids=t->src[2];
        if(!strstr(w,"_exps.weight") || sscanf(w,"blk.%d.",&l)!=1 || l<0 || l>=64 ||
           !ready[l] || (routes[l]!=ids && (!ids || ids->view_src!=routes[l]))) {
            fprintf(stderr,"IW_NANO_UNPAGED %s ids=%s\n",w,ids?ggml_get_name(ids):"(null)");
            fail("expert matmul without matching checked route");
        }
        if(strstr(w,"ffn_down_exps.weight")) {
            ready[l]=false; routes[l]=NULL;
            /* Boundary: next controller call may evict this layer only after this op completes. */
            return true;
        }
    }
    return !ask;
}
void ggml_backend_sched_set_eval_callback(ggml_backend_sched_t s,ggml_backend_sched_eval_callback cb,void *data) {
    void (*fn)(ggml_backend_sched_t,ggml_backend_sched_eval_callback,void*) =
        dlsym(RTLD_NEXT,"ggml_backend_sched_set_eval_callback");
    if(!fn) fail("missing pinned scheduler API");
    const char *fd=getenv("IW_NANO_CONTROL_FD");
    if(!fd) {fn(s,cb,data);return;}
    if(cb) fail("an evaluation callback is already configured");
    control=atoi(fd);
    fn(s,eval,NULL);
}
