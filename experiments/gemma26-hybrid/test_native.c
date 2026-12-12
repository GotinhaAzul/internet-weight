#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <sys/mman.h>
#include "ggml.h"
#include "ggml-backend.h"
enum { dim = 32, experts = 128, span = dim * experts * 18, memsz = 2 * span };
#define C(x) do { if (!(x)) { fprintf(stderr, "check failed: %s\n", #x); return 3; } } while (0)
int main(void) {
    int fd = atoi(getenv("IW_GEMMA_MODEL_FD"));
    uint8_t * p = mmap(NULL, memsz, PROT_READ, MAP_SHARED, fd, 0);
    C(p != MAP_FAILED);
    ggml_backend_load_all_from_path(getenv("IW_BIN"));
    ggml_backend_t cpu = ggml_backend_init_by_name("CPU", NULL);
    C(cpu != NULL);
    struct ggml_context * ctx = ggml_init((struct ggml_init_params){ .mem_size = 1<<20, .no_alloc = true });
    C(ctx != NULL);
    struct ggml_cgraph * g = ggml_new_graph_custom(ctx, 64, false);
    C(g != NULL);
    ggml_backend_buffer_t wb = ggml_backend_cpu_buffer_from_ptr(p, memsz);
    C(wb != NULL);
    struct ggml_tensor *u = ggml_new_tensor_3d(ctx,GGML_TYPE_Q4_0,dim,dim,experts);
    struct ggml_tensor *d = ggml_new_tensor_3d(ctx,GGML_TYPE_Q4_0,dim,dim,experts);
    ggml_set_name(u,"blk.0.ffn_gate_up_exps.weight");
    ggml_set_name(d,"blk.0.ffn_down_exps.weight");
    C(ggml_backend_tensor_alloc(wb,u,p) == GGML_STATUS_SUCCESS);
    C(ggml_backend_tensor_alloc(wb,d,p+span) == GGML_STATUS_SUCCESS);
    struct ggml_tensor * scores = ggml_new_tensor_2d(ctx,GGML_TYPE_F32,experts,1);
    struct ggml_tensor * x = ggml_new_tensor_3d(ctx,GGML_TYPE_F32,dim,1,1);
    struct ggml_tensor * ids = ggml_argsort_top_k(ctx,scores,8);
    ggml_set_name(ids->src[0],"ffn_moe_argsort-0");
    ggml_set_name(ids,"ffn_moe_topk-0");
    struct ggml_tensor * y = ggml_mul_mat_id(ctx,u,x,ids);
    struct ggml_tensor * z = ggml_mul_mat_id(ctx,d,y,ids);
    ggml_set_input(x);
    ggml_set_input(scores);
    ggml_set_output(z);
    ggml_build_forward_expand(g,z);
    ggml_backend_sched_t sched = ggml_backend_sched_new(&cpu,NULL,1,64,false,false);
    C(sched != NULL);
    ggml_backend_sched_set_eval_callback(sched,NULL,NULL);
    C(ggml_backend_sched_alloc_graph(sched,g));
    float sv[experts], xv[dim], zv[dim*8];
    for (int i=0; i<experts; i++) sv[i] = (i >= 92 && i < 100) ? (float)i : -1.0f;
    for (int i=0; i<dim; i++) xv[i] = i + 1;
    ggml_backend_tensor_set(scores,sv,0,sizeof(sv));
    ggml_backend_tensor_set(x,xv,0,sizeof(xv));
    C(ggml_backend_sched_graph_compute(sched,g) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(z,zv,0,sizeof(zv));
    C(fwrite(zv,1,sizeof(zv),stdout)==sizeof(zv));
    return 0;
}
