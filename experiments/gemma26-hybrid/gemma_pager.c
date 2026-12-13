/* Experimental Linux CPU mmap hook for pinned llama.cpp b13046 and Gemma4 26B.
 * Wire messages are 76 bytes: kind ('R', 'N', 'D'), tensor ('-', 'U', 'G', 'D'),
 * two zero bytes, LE layer and token counts, and a 512-bit expert mask.
 * N is acknowledged with 'Y' only after the exact physical ranges are ready.
 * D means the scheduler synchronized the node, so its pages may be reclaimed.
 */
#define _GNU_SOURCE
#include "ggml.h"
#include "ggml-backend.h"
#include <dlfcn.h>
#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

enum { LAYERS = 30, EXPERTS = 128, TOP_K = 8, MAX_BATCH = 512, MASK_BYTES = 64 };
enum { ROUTED = 1, UP = 2, GATE = 4, DOWN = 8, FUSED = 16 };
struct routing {
    uint8_t mask[MASK_BYTES];
    uint32_t tokens;
    unsigned state, router_nodes;
};
static struct routing routes[LAYERS];
static int control = -1, started = 0, registered = 0;
static ggml_backend_sched_t registered_sched;
static uintptr_t mapped;
static size_t mapped_bytes;
static struct ggml_tensor * pending;
static unsigned pending_weight;
static unsigned pending_layer;

static void die(const char * why) {
    fprintf(stderr, "IW_GEMMA_HOOK stopped: %s\n", why);
    _exit(86);
}

static int fd_env(const char * key) {
    const char * value = getenv(key);
    char * end;
    if (!value || !*value) die("required inherited fd missing");
    errno = 0;
    long fd = strtol(value, &end, 10);
    if (errno || *end || fd < 3 || fd > INT_MAX) die("invalid inherited fd");
    return fd;
}

static int is_model(int fd) {
    if (!getenv("IW_GEMMA_MODEL_FD") || fd < 0) return 0;
    struct stat file, target;
    if (fstat(fd, &file)) return 0;
    if (fstat(fd_env("IW_GEMMA_MODEL_FD"), &target)) die("model fd unavailable");
    return file.st_dev == target.st_dev && file.st_ino == target.st_ino;
}

static void * map_model(void * addr, size_t n, int prot, int flags, int fd, off64_t off, int wide) {
    static void * (*f64)(void *, size_t, int, int, int, off64_t);
    static void * (*f)(void *, size_t, int, int, int, off_t);
    if (!f64) f64 = dlsym(RTLD_NEXT, "mmap64");
    if (!f) f = dlsym(RTLD_NEXT, "mmap");
    if (!f || !f64) die("missing libc mmap");
    int mine = is_model(fd);
    if (mine) {
        if (off || (flags & MAP_TYPE) != MAP_SHARED || prot != PROT_READ || mapped) {
            die("model requires one shared read-only mapping at offset zero");
        }
        flags &= ~MAP_POPULATE;
    }
    void * ptr = wide ? f64(addr, n, prot, flags, fd, off) : f(addr, n, prot, flags, fd, off);
    if (mine && ptr != MAP_FAILED) {
        mapped = (uintptr_t) ptr;
        mapped_bytes = n;
        if (madvise(ptr, n, MADV_RANDOM)) die("cannot disable mmap readahead");
        fprintf(stderr, "IW_GEMMA_MAP %zu\n", n);
    }
    return ptr;
}

void * mmap(void * p, size_t n, int prot, int flags, int fd, off_t off) {
    return map_model(p, n, prot, flags, fd, off, 0);
}
void * mmap64(void * p, size_t n, int prot, int flags, int fd, off64_t off) {
    return map_model(p, n, prot, flags, fd, off, 1);
}
int posix_madvise(void * p, size_t n, int hint) {
    static int (*f)(void *, size_t, int);
    if (!f) f = dlsym(RTLD_NEXT, "posix_madvise");
    if (!f) die("missing libc posix_madvise");
    if (hint == POSIX_MADV_WILLNEED && mapped && (uintptr_t) p >= mapped &&
        (uintptr_t) p - mapped < mapped_bytes) return 0;
    return f(p, n, hint);
}

static void set_u32(uint8_t * out, uint32_t n) {
    for (unsigned i = 0; i < 4; ++i) out[i] = (uint8_t)(n >> (i * 8));
}

static void notify(char kind, char tensor, unsigned layer) {
    uint8_t message[12 + MASK_BYTES] = { (uint8_t)kind, (uint8_t)tensor, 0, 0 };
    set_u32(message + 4, layer);
    set_u32(message + 8, routes[layer].tokens);
    memcpy(message + 12, routes[layer].mask, MASK_BYTES);
    for (size_t off = 0; off < sizeof message; ) {
        const ssize_t sent = send(control, message + off, sizeof message - off, MSG_NOSIGNAL);
        if (sent < 0 && errno == EINTR) continue;
        if (sent <= 0) die("controller write");
        off += sent;
    }
    if (kind == 'N') {
        char ack;
        ssize_t n;
        do n = recv(control, &ack, 1, 0); while (n < 0 && errno == EINTR);
        if (n != 1 || ack != 'Y') die("controller did not acknowledge weight bytes");
    }
}

/* Format layer IDs without permissive sscanf parsing (no sign or leading zeros). */
static int suffix_layer(const char * name, const char * prefix, const char * suffix) {
    size_t n = strlen(prefix);
    if (strncmp(name, prefix, n)) return -1;
    const char * p = name + n;
    if (*p < '0' || *p > '9') return -1;
    if (*p == '0' && p[1] >= '0' && p[1] <= '9') return -1;
    unsigned layer = 0;
    for (; *p >= '0' && *p <= '9'; ++p) {
        layer = (layer * 10) + (*p - '0');
        if (layer >= LAYERS) return -1;
    }
    return strcmp(p, suffix) ? -1 : (int)layer;
}

static unsigned real_mask(struct ggml_tensor * ids, unsigned first, uint8_t result[MASK_BYTES]) {
    if (!ids || ids->type != GGML_TYPE_I32 || ids->ne[0] != first || ids->ne[1] < 1 ||
        ids->ne[1] > MAX_BATCH || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        ids->nb[0] != 4 || ids->nb[1] < TOP_K * 4 ||
        !ids->buffer || !ggml_backend_buffer_is_host(ids->buffer)) die("invalid CPU router shape");
    for (int64_t pos = 0; pos < ids->ne[1]; ++pos) {
        int32_t id[TOP_K];
        ggml_backend_tensor_get(ids, id, pos * ids->nb[1], sizeof id);
        for (unsigned k = 0; k < TOP_K; ++k) {
            if (id[k] < 0 || id[k] >= EXPERTS) die("router expert not in pinned Gemma range");
            for (unsigned j = 0; j < k; ++j) if (id[k] == id[j]) die("duplicate route expert");
            result[id[k] / 8] |= 1u << (id[k] % 8);
        }
    }
    return ids->ne[1];
}

static unsigned tensor_kind(const char * name, int * layer) {
    if ((*layer = suffix_layer(name, "blk.", ".ffn_gate_up_exps.weight")) >= 0) return UP | FUSED;
    if ((*layer = suffix_layer(name, "blk.", ".ffn_up_exps.weight")) >= 0) return UP;
    if ((*layer = suffix_layer(name, "blk.", ".ffn_gate_exps.weight")) >= 0) return GATE;
    if ((*layer = suffix_layer(name, "blk.", ".ffn_down_exps.weight")) >= 0) return DOWN;
    if (strstr(name, "_exps.weight")) die("unrecognized expert tensor");
    return 0;
}

static bool evaluate(struct ggml_tensor * node, bool ask, void * userdata) {
    (void)userdata;
    int layer = suffix_layer(ggml_get_name(node), "ffn_moe_argsort-", "");
    unsigned route_bit = 1;
    if (layer < 0) {
        layer = suffix_layer(ggml_get_name(node), "ffn_moe_topk-", "");
        route_bit = 2;
    }
    if (layer >= 0) {
        if (ask) return true;
        uint8_t mask[MASK_BYTES] = { 0 };
        unsigned count = real_mask(node, route_bit == 1 ? EXPERTS : TOP_K, mask);
        struct routing * r = &routes[layer];
        if (!(r->state & ROUTED) || (r->state & DOWN)) {
            if (pending) die("new route before an expert node completed");
            if (route_bit != 1) die("top-k view without pinned argsort callback");
            r->state = ROUTED;
            r->tokens = count;
            r->router_nodes = route_bit;
            memcpy(r->mask, mask, MASK_BYTES);
            notify('R', '-', layer);
        } else {
            if ((r->router_nodes & route_bit) || r->tokens != count ||
                memcmp(r->mask, mask, MASK_BYTES)) die("unexpected duplicate router callback");
            r->router_nodes |= route_bit;
        }
        return true;
    }

    unsigned kind = 0;
    struct ggml_tensor * w = NULL;
    for (unsigned i = 0; i < GGML_MAX_SRC; ++i) {
        if (!node->src[i]) continue;
        unsigned k = tensor_kind(ggml_get_name(node->src[i]), &layer);
        if (!k) continue;
        if (i != 0 || node->op != GGML_OP_MUL_MAT_ID) die("expert used by an unguarded graph operation");
        kind = k;
        w = node->src[i];
        break;
    }
    if (!kind) return !ask;
    struct routing * r = &routes[layer];
    char wire_kind = kind & UP ? 'U' : (kind == GATE ? 'G' : 'D');
    if (ask) {
        if (!mapped || !w->data || (uintptr_t)w->data < mapped ||
            (uintptr_t)w->data - mapped >= mapped_bytes ||
            ggml_nbytes(w) > mapped_bytes - ((uintptr_t)w->data - mapped) ||
            !w->buffer || !ggml_backend_buffer_is_host(w->buffer) ||
            !ggml_is_contiguous(w) || w->ne[2] != EXPERTS || w->ne[3] != 1) {
            die("expert tensor is not contiguous, directly mmap-backed CPU storage");
        }
        if (!(r->state & ROUTED) || pending || (r->state & (DOWN | (kind & ~FUSED))) ||
            (kind == GATE && (!(r->state & UP) || (r->state & FUSED))) ||
            (kind == DOWN && (!(r->state & UP) || !(r->state & (GATE | FUSED))))) {
            die("expert operation lacks a fresh route or violates pinned layer order");
        }
        uint8_t mask[MASK_BYTES] = { 0 };
        if (real_mask(node->src[2], TOP_K, mask) != r->tokens || memcmp(mask, r->mask, MASK_BYTES)) {
            die("expert operation IDs do not match router output");
        }
        notify('N', wire_kind, layer);
        pending = node;
        pending_layer = layer;
        pending_weight = kind;
        return true;
    }
    if (pending != node || pending_layer != (unsigned)layer || pending_weight != kind) {
        die("post-compute acknowledgement without matching expert operation");
    }
    pending = NULL;
    r->state |= kind;
    notify('D', wire_kind, layer);
    return true;
}

void ggml_backend_sched_set_eval_callback(ggml_backend_sched_t sched, ggml_backend_sched_eval_callback callback,
                                          void * userdata) {
    static void (*native)(ggml_backend_sched_t, ggml_backend_sched_eval_callback, void *);
    if (!native) native = dlsym(RTLD_NEXT, "ggml_backend_sched_set_eval_callback");
    if (!native) die("missing pinned scheduler");
    if (!getenv("IW_GEMMA_CONTROL_FD")) {
        native(sched, callback, userdata);
        return;
    }
    if (callback) die("another scheduler callback is not supported");
    if (registered && registered_sched != sched) die("multiple scheduler contexts are not supported");
    registered_sched = sched;
    registered = 1;
    if (!started) {
        control = fd_env("IW_GEMMA_CONTROL_FD");
        (void)fd_env("IW_GEMMA_MODEL_FD");
        started = 1;
        fprintf(stderr, "IW_GEMMA_HOOK protocol=1\n");
    }
    native(sched, evaluate, NULL);
}
