/* Linux single-slot CPU, llama.cpp Qwen3-Next, build 13046. Native graph callback blocks until
   the exact routed expert rows have been supplied into the sparse file. */
#define _GNU_SOURCE
#include "ggml.h"
#include "ggml-backend.h"
#include <dlfcn.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>
static int sock=-1,ready[48];static struct stat model,ple_model; static int ple_ready;static void *mapping;static size_t maplen;
static void fail(const char *s){fprintf(stderr,"pager stopped: %s\n",s);_exit(86);}
static int seen(int fd, struct stat * target, const char * var){
 struct stat f;if(fd<0||fstat(fd,&f))return 0;
 if(!target->st_ino){const char *s=getenv(var);if(!s||fstat(atoi(s),target))return 0;}
 return f.st_dev==target->st_dev&&f.st_ino==target->st_ino;
}
static int ours(int fd){return seen(fd,&model,"IW_SPARSE_MODEL_FD")||seen(fd,&ple_model,"IW_PLE_MODEL_FD");}
static void put_exact(int s,const void *v,size_t n){
 const char *p=v;while(n){ssize_t k=send(s,p,n,MSG_NOSIGNAL);if(k<0&&errno==EINTR)continue;if(k<=0)fail("PLE controller write");p+=k;n-=k;}
}
static void await_yes(int s){char ack;ssize_t k;do k=recv(s,&ack,1,0);while(k<0&&errno==EINTR);if(k!=1||ack!='Y')fail("PLE weights unavailable");}
void ple_prefetch(const struct ggml_tensor *,const int32_t *,size_t) __asm__("_Z19llama_prefetch_rowsPK11ggml_tensorPKim");
void ple_prefetch(const struct ggml_tensor *t,const int32_t *ids,size_t n){
 const char *s=getenv("IW_PLE_CONTROL_FD");
 if(!s||strcmp(t->name,"per_layer_token_embd.weight")){
  static void(*f)(const struct ggml_tensor*,const int32_t*,size_t);
  if(!f)f=dlsym(RTLD_NEXT,"_Z19llama_prefetch_rowsPK11ggml_tensorPKim");
  if(!f)fail("missing native prefetch");
  f(t,ids,n);return;
 }
 if(!n||n>4096||t->ne[0]!=160||t->ne[1]!=320001536)fail("bad PLE row shape");
 if(getenv("IW_PLE_PAGE_WINDOW")&&ple_ready)fail("PLE prefetch before previous gather completed");
 uint32_t count=n;
 for(size_t i=0;i<n;i++)if(ids[i]<0||ids[i]>=t->ne[1])fail("bad PLE row");
 int fd=atoi(s);put_exact(fd,&count,4);put_exact(fd,ids,n*4);await_yes(fd);
 ple_ready=1;fprintf(stderr,"IW_PLE rows=%zu\n",n);
}
static void *mapf(void *a,size_t n,int p,int flags,int fd,off64_t off,int wide){
 static void *(*f64)(void*,size_t,int,int,int,off64_t);static void *(*f)(void*,size_t,int,int,int,off_t);
 if(!f64)f64=dlsym(RTLD_NEXT,"mmap64");
 if(!f)f=dlsym(RTLD_NEXT,"mmap");
 int mine=ours(fd);if(mine)flags&=~MAP_POPULATE;
 void *r=wide?f64(a,n,p,flags,fd,off):f(a,n,p,flags,fd,(off_t)off);
 if(mine&&r!=MAP_FAILED){mapping=r;maplen=n;if(!getenv("IW_DISK_CORE")||!seen(fd,&model,"IW_SPARSE_MODEL_FD"))madvise(r,n,MADV_RANDOM);fprintf(stderr,"IW_MAP no populate bytes=%zu\n",n);}
 return r;
}
void *mmap(void *a,size_t n,int p,int flags,int fd,off_t off){return mapf(a,n,p,flags,fd,off,0);}
void *mmap64(void *a,size_t n,int p,int flags,int fd,off64_t off){return mapf(a,n,p,flags,fd,off,1);}
int posix_madvise(void *p,size_t n,int a){static int(*f)(void*,size_t,int);if(!f)f=dlsym(RTLD_NEXT,"posix_madvise");if(a==POSIX_MADV_WILLNEED&&mapping&&(uintptr_t)p>=(uintptr_t)mapping&&(uintptr_t)p-(uintptr_t)mapping<maplen)return 0;return f(p,n,a);}
static void notify(int il,int rows,uint8_t ids[64]){uint8_t r[72];memcpy(r,&il,4);memcpy(r+4,&rows,4);memcpy(r+8,ids,64);for(size_t j=0;j<72;){ssize_t k=send(sock,r+j,72-j,MSG_NOSIGNAL);if(k<0&&errno==EINTR)continue;if(k<=0)fail("controller write");j+=k;}char ack;ssize_t k;do k=recv(sock,&ack,1,0);while(k<0&&errno==EINTR);if(k!=1||ack!='Y')fail("weights unavailable");fprintf(stderr,"IW_ROUTE %d %d ",il,rows);for(int i=0;i<64;i++)fprintf(stderr,"%02x",ids[i]);fputc('\n',stderr);ready[il]=1;}
static bool eval(struct ggml_tensor*t,bool ask,void *ud){(void)ud;
 int il=-1,k=0;const char *n=ggml_get_name(t),*w=t->src[0]?ggml_get_name(t->src[0]):"";
 if(ask&&t->op==GGML_OP_GET_ROWS&&!strcmp(w,"per_layer_token_embd.weight")){
   if(!ple_ready)fail("PLE gather without remote row supply");
   ple_ready=0;
 }
 if(t->type==GGML_TYPE_I32&&(sscanf(n,"ffn_moe_topk-%d%n",&il,&k)==1||sscanf(n,"ffn_moe_argsort-%d%n",&il,&k)==1)&&!n[k]){
  if(il<0||il>=48||t->ne[0]<10||t->ne[1]<1||t->ne[1]>512||t->ne[2]!=1||t->ne[3]!=1||t->nb[0]!=4){fprintf(stderr,"IW_BAD_ROUTE %s il=%d ne=%lld,%lld,%lld,%lld nb0=%zu\n",n,il,(long long)t->ne[0],(long long)t->ne[1],(long long)t->ne[2],(long long)t->ne[3],t->nb[0]);fail("bad router shape");}
  if(ask)return true;
  uint8_t m[64]={0};for(int row=0;row<t->ne[1];row++){int32_t id[10];ggml_backend_tensor_get(t,id,row*t->nb[1],40);for(int j=0;j<10;j++){if(id[j]<0||id[j]>=512)fail("bad expert id");m[id[j]/8]|=1u<<(id[j]%8);}}
  notify(il,t->ne[1],m);return true;
 }
 if(ask&&t->op==GGML_OP_MUL_MAT_ID&&strstr(w,"_exps.weight")){if(sscanf(w,"blk.%d.",&il)!=1||il<0||il>=48||!ready[il])fail("missing router callback before expert matmul");if(strstr(w,"ffn_down_exps.weight"))ready[il]=0;}
 return !ask;
}
/* Local core needs no expert callbacks, but must never compute over a hole
   in the PLE memfd if a future loader stops prefetching the table. */
static bool ple_eval(struct ggml_tensor *t, bool ask, void *ud){
 (void)ud;
 if(t->op==GGML_OP_GET_ROWS&&t->src[0]&&!strcmp(ggml_get_name(t->src[0]),"per_layer_token_embd.weight")){
  if(getenv("IW_PLE_PAGE_WINDOW")){
   if(ask){
    if(ple_ready!=1)fail("PLE gather without remote row supply");
    ple_ready=2;
    return true; /* b13046 invokes the post-compute callback after backend synchronization */
   }
   if(ple_ready!=2)fail("PLE gather completion without a pending gather");
   ple_ready=0;
  }else if(ask){
   if(!ple_ready)fail("PLE gather without remote row supply");
   ple_ready=0;
  }
 }
 return !ask;
}
void ggml_backend_sched_set_eval_callback(ggml_backend_sched_t s,ggml_backend_sched_eval_callback cb,void *d){
 static void(*f)(ggml_backend_sched_t,ggml_backend_sched_eval_callback,void*);
 if(!f)f=dlsym(RTLD_NEXT,"ggml_backend_sched_set_eval_callback");
 if(!f)fail("missing scheduler");
 const char*x=getenv("IW_SPARSE_CONTROL_FD");
 if(!x&&!getenv("IW_PLE_CONTROL_FD")){f(s,cb,d);return;}
 if(cb)fail("another callback exists");
 if(x){sock=atoi(x);f(s,eval,0);}
 else f(s,ple_eval,0);
}

