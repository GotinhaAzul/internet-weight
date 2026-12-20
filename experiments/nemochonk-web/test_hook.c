/* Offline protocol and dependency test. Include the actual callback, substitute
 * two tensor accessors, and use a real Unix socketpair. Requires pinned headers. */
#include "pager.c"
#include <assert.h>

const char * ggml_get_name(const struct ggml_tensor *t) { return t->name; }
void ggml_backend_tensor_get(const struct ggml_tensor *t,void *dst,size_t offset,size_t n) {
    assert(offset+n<=3*16*sizeof(int32_t));
    memcpy(dst,(const uint8_t *)t->data+offset,n);
}

int main(int argc,char **argv) {
    bool bad_dependency=argc==2 && !strcmp(argv[1],"mismatch");
    bool duplicate=argc==2 && !strcmp(argv[1],"duplicate");
    int pair[2];
    assert(!socketpair(AF_UNIX,SOCK_STREAM,0,pair));
    control=pair[0];
    assert(send(pair[1],"Y",1,0)==1);
    int32_t a[3][16]={{0}}; /* Non-contiguous rows deliberately include padding. */
    for (int i=0;i<10;i++) {
        a[0][i]=i; a[1][i]=i+5; a[2][i]=i+490;
    }
    if (duplicate) a[0][1]=a[0][0];
    struct ggml_tensor route={.type=GGML_TYPE_I32,.ne={10,3,1,1},
        .nb={4,sizeof a[0],sizeof a,sizeof a},.data=a,.name="ffn_moe_topk-3"};
    assert(eval(&route,true,NULL));
    assert(eval(&route,false,NULL));
    uint8_t rec[72];
    assert(recv(pair[1],rec,sizeof rec,MSG_WAITALL)==sizeof rec);
    assert(rec[0]==3 && rec[4]==3);
    for (int i=0;i<512;i++) {
        bool set=(rec[8+i/8] & (1u<<(i%8)))!=0;
        assert(set==(i<15 || (i>=490 && i<500)));
    }
    struct ggml_tensor view={.view_src=&route}, unrelated={.name="unrelated"};
    struct ggml_tensor weight={.name="blk.3.ffn_up_exps.weight"};
    struct ggml_tensor mm={.op=GGML_OP_MUL_MAT_ID,.src={&weight,NULL,&view}};
    if (bad_dependency) mm.src[2]=&unrelated;
    assert(!eval(&mm,true,NULL));
    strcpy(weight.name,"blk.3.ffn_down_exps.weight");
    assert(eval(&mm,true,NULL));
    assert(!ready[3] && routes[3]==NULL);
    close(pair[0]);close(pair[1]);
    return 0;
}
