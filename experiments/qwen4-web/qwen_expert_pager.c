/* Linux single-slot CPU, llama.cpp Qwen4 PLE revision 758aae5. Native graph callback blocks until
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
static int sock=-1,ready[41];static struct stat model;static void *mapping;static size_t maplen;
static void fail(const char *s){fprintf(stderr,"pager stopped: %s\n",s);_exit(86);}
static int ours(int fd){if(!model.st_ino){const char *s=getenv("IW_SPARSE_MODEL_FD");if(!s||fstat(atoi(s),&model))return 0;}struct stat f;return fd>=0&&!fstat(fd,&f)&&f.st_dev==model.st_dev&&f.st_ino==model.st_ino;}
static void *mapf(void *a,size_t n,int p,int flags,int fd,off64_t off,int wide){
 static void *(*f64)(void*,size_t,int,int,int,off64_t);static void *(*f)(void*,size_t,int,int,int,off_t);
 if(!f64)f64=dlsym(RTLD_NEXT,"mmap64");
 if(!f)f=dlsym(RTLD_NEXT,"mmap");
 int mine=ours(fd);if(mine)flags&=~MAP_POPULATE;
 void *r=wide?f64(a,n,p,flags,fd,off):f(a,n,p,flags,fd,(off_t)off);
 if(mine&&r!=MAP_FAILED){mapping=r;maplen=n;madvise(r,n,MADV_RANDOM);fprintf(stderr,"IW_MAP no populate bytes=%zu\n",n);}
 return r;
}
void *mmap(void *a,size_t n,int p,int flags,int fd,off_t off){return mapf(a,n,p,flags,fd,off,0);}
void *mmap64(void *a,size_t n,int p,int flags,int fd,off64_t off){return mapf(a,n,p,flags,fd,off,1);}
int posix_madvise(void *p,size_t n,int a){static int(*f)(void*,size_t,int);if(!f)f=dlsym(RTLD_NEXT,"posix_madvise");if(a==POSIX_MADV_WILLNEED&&mapping&&(uintptr_t)p>=(uintptr_t)mapping&&(uintptr_t)p-(uintptr_t)mapping<maplen)return 0;return f(p,n,a);}
static void notify(int il,int rows,uint8_t ids[32]){uint8_t r[40];memcpy(r,&il,4);memcpy(r+4,&rows,4);memcpy(r+8,ids,32);for(size_t j=0;j<40;){ssize_t k=send(sock,r+j,40-j,MSG_NOSIGNAL);if(k<0&&errno==EINTR)continue;if(k<=0)fail("controller write");j+=k;}char ack;ssize_t k;do k=recv(sock,&ack,1,0);while(k<0&&errno==EINTR);if(k!=1||ack!='Y')fail("weights unavailable");fprintf(stderr,"IW_ROUTE %d %d ",il,rows);for(int i=0;i<32;i++)fprintf(stderr,"%02x",ids[i]);fputc('\n',stderr);ready[il]=1;}
static bool eval(struct ggml_tensor*t,bool ask,void *ud){(void)ud;
 int il=-1,k=0;const char *n=ggml_get_name(t),*w=t->src[0]?ggml_get_name(t->src[0]):"";
 if(t->type==GGML_TYPE_I32&&(sscanf(n,"ffn_moe_topk-%d%n",&il,&k)==1||sscanf(n,"ffn_moe_argsort-%d%n",&il,&k)==1)&&!n[k]){
  if(il==39&&getenv("IW_QWEN_PIN_LAST"))return !ask;
  if(il<0||il>=41||t->ne[0]<8||t->ne[1]<1||t->ne[1]>512||t->ne[2]!=1||t->ne[3]!=1||t->nb[0]!=4){fprintf(stderr,"IW_BAD_ROUTE %s il=%d ne=%lld,%lld,%lld,%lld nb0=%zu\n",n,il,(long long)t->ne[0],(long long)t->ne[1],(long long)t->ne[2],(long long)t->ne[3],t->nb[0]);fail("bad router shape");}
  if(ask)return true;
  uint8_t m[32]={0};for(int row=0;row<t->ne[1];row++){int32_t id[8];ggml_backend_tensor_get(t,id,row*t->nb[1],32);for(int j=0;j<8;j++){if(id[j]<0||id[j]>=256)fail("bad expert id");m[id[j]/8]|=1u<<(id[j]%8);}}
  notify(il,t->ne[1],m);return true;
 }
 if(ask&&t->op==GGML_OP_MUL_MAT_ID&&strstr(w,"_exps.weight")){if(sscanf(w,"blk.%d.",&il)!=1||il<0||il>=41||(!ready[il]&&!(il==39&&getenv("IW_QWEN_PIN_LAST"))))fail("missing router callback before expert matmul");if(strstr(w,"ffn_down_exps.weight"))ready[il]=0;}
 return !ask;
}
void ggml_backend_sched_set_eval_callback(ggml_backend_sched_t s,ggml_backend_sched_eval_callback cb,void *d){static void(*f)(ggml_backend_sched_t,ggml_backend_sched_eval_callback,void*);if(!f)f=dlsym(RTLD_NEXT,"ggml_backend_sched_set_eval_callback");if(!f)fail("missing scheduler");const char*x=getenv("IW_SPARSE_CONTROL_FD");if(!x){f(s,cb,d);return;}if(cb)fail("another callback exists");sock=atoi(x);f(s,eval,0);}

