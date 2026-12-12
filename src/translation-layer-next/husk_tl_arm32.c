/* SPDX-License-Identifier: GPL-2.0-or-later */
/*
 * ARM32 → AArch64 translation. Guest code lives in a 32-bit address space; the
 * JIT region holds AArch64 that implements it. See husk-tl-arm32.h.
 */
#define _DARWIN_C_SOURCE
#include "husk-tl-arm32.h"

#include <inttypes.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <fcntl.h>
#include <unistd.h>
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <math.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <zlib.h>

#include "husk-tl-bionic.h"
#include "husk-tl-dvm-internal.h"
#include "husk-tl-internal.h"
#include "husk-tl-jni.h"
#include "husk-tl-jni-internal.h"
#include "husk-tl-ld.h"
#include "husk-tl-xmem.h"

void *tl_nwindow_get(void);

#define A32_TAG  0xA320000000000000ull
#define GSIZE    (256u << 20)
#define GHEAP    0x00100000u
#define GSTACK   (GSIZE - 0x20000u)
#define IMP_BASE     0x0F000000u
#define JNI_IMP_BASE 0x0F400000u
#define IMP_SLOT     16u
#define JNI_VM_GETENV (JNI_IMP_BASE + 512u * IMP_SLOT)
#define JNI_ENV      0x0F800000u
#define JNI_VM       0x0F810000u
#define SENTINEL     0x0FFF0000u
#define MAX_IMP      2048

enum { R_SP = 13, R_LR = 14, R_PC = 15 };

typedef struct {
    uint32_t r[16];
    uint32_t cpsr;          /* NZCV in 31..28, T in bit 5 */
    uint32_t fpscr;
    uint64_t d[16];
} a32_cpu;

static uint8_t *Gmem;
static size_t Gcap;
static uint32_t Gheap;
static a32_cpu CPU;
static pthread_mutex_t Glk = PTHREAD_MUTEX_INITIALIZER;
static _Thread_local int Gdepth;
static int Gunk;
static uint8_t ITn, ITcond, ITmask;
static int Gnimp;
static void *Gimp_fn[MAX_IMP];
static char Gimp_name[MAX_IMP][96];
static bool Gused;
static int nM;
static void *Hptr[4096];
static int nHptr = 1;
static uint32_t G_errno_va, G_ctype_va, G_tolower_va, G_toupper_va, G_sf_va, G_guard_va;
static uint32_t G_glstr_va[16];
static uint32_t G_glstr_key[16];
static int G_glstr_n;
static FILE *Gfiles[512];
static int Gnfiles = 4;
/* guest globals declared at top */
static FILE *Gfiles[512];

static jobj *Ghand[4096];
static int Gnhand = 1;

static uint8_t *host(uint32_t va)
{
    if (!Gmem || va >= Gcap) return NULL;
    return Gmem + va;
}

static uint32_t halloc(uint32_t n)
{
    n = (n + 15u) & ~15u;
    if (Gheap + n >= IMP_BASE) return 0;
    uint32_t p = Gheap; Gheap += n; return p;
}

static uint32_t to_h(jobj *o)
{
    if (!o) return 0;
    for (int i = 1; i < Gnhand; i++) if (Ghand[i] == o) return (uint32_t)i;
    if (Gnhand >= 4096) Gnhand = 1;
    int i = Gnhand++;
    Ghand[i] = o;
    o->refs++;
    return (uint32_t)i;
}
static jobj *from_h(uint32_t h) { return h && h < 4096 ? Ghand[h] : NULL; }

void *tl_a32_sym_tag(uint32_t va) { return va ? (void *)(uintptr_t)(A32_TAG | va) : NULL; }
bool tl_a32_is_fn(const void *p) { return p && ((uintptr_t)p >> 32) == 0xA3200000u; }
uint32_t tl_a32_va(const void *p) { return (uint32_t)(uintptr_t)p; }
bool tl_a32_active(void) { return Gused; }
uint8_t *tl_a32_host(uint32_t va) { return host(va); }
uint32_t tl_a32_alloc(uint32_t n) { return Gmem ? halloc(n) : 0; }
uint32_t tl_a32_intern_host(void *p)
{
    if (!p) return 0;
    for (int i = 1; i < nHptr; i++) if (Hptr[i] == p) return (uint32_t)i;
    if (nHptr >= 4096) return 0;
    int i = nHptr++;
    Hptr[i] = p;
    return (uint32_t)i;
}
void *tl_a32_hostptr(uint32_t h) { return h && h < 4096 ? Hptr[h] : NULL; }
uint32_t tl_a32_env_va(void) { return JNI_ENV; }
uint32_t tl_a32_vm_va(void) { return JNI_VM; }
uint32_t tl_a32_ref(jobj *o) { return to_h(o); }

void tl_a32_reset(void)
{
    Gheap = GHEAP;
    Gused = false;
    Gnhand = 1;
    nM = 0;
    nHptr = 1;
    memset(Ghand, 0, sizeof(Ghand));
    memset(Hptr, 0, sizeof(Hptr));
    memset(&CPU, 0, sizeof(CPU));
    Gunk = 0; ITn = 0;
    G_errno_va = G_ctype_va = G_tolower_va = G_toupper_va = G_sf_va = G_guard_va = 0;
    G_glstr_n = 0;
    memset(Gfiles, 0, sizeof(Gfiles)); Gnfiles = 4;
}

bool tl_a32_is_elf(const uint8_t *f, size_t n)
{
    return f && n >= 52 && memcmp(f, "\x7f""ELF", 4) == 0 && f[4] == 1 && f[5] == 1
        && f[18] == 40 && f[19] == 0;   /* EM_ARM little-endian ELF32 */
}

/* ------------------------------------------------------------------ imports */

static uint32_t imp_va(int i) { return IMP_BASE + (uint32_t)i * IMP_SLOT; }

static uint32_t load32(uint32_t a);
static int32_t a32_call_inner(uint32_t pc, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3);

static int intern_imp(const char *name, void *fn, int kind)
{
    (void)kind;
    for (int i = 0; i < Gnimp; i++) if (!strcmp(Gimp_name[i], name)) return i;
    if (Gnimp >= MAX_IMP) { tl_log_line("a32: import table full (%s)", name); return -1; }
    int i = Gnimp++;
    snprintf(Gimp_name[i], sizeof(Gimp_name[0]), "%s", name);
    Gimp_fn[i] = fn;
    return i;
}

static void *wrap_memcpy(uint32_t d, uint32_t s, uint32_t n)
{
    uint8_t *D = host(d), *S = host(s);
    if (D && S) memcpy(D, S, n);
    return (void *)(uintptr_t)d;
}
static void *wrap_memmove(uint32_t d, uint32_t s, uint32_t n)
{
    uint8_t *D = host(d), *S = host(s);
    if (D && S) memmove(D, S, n);
    return (void *)(uintptr_t)d;
}
static void *wrap_memset(uint32_t d, uint32_t c, uint32_t n)
{
    uint8_t *D = host(d); if (D) memset(D, (int)c, n); return (void *)(uintptr_t)d;
}
static uint32_t wrap_strlen(uint32_t s) { const char *p = (const char *)host(s); return p ? (uint32_t)strlen(p) : 0; }
static int wrap_strcmp(uint32_t a, uint32_t b)
{
    const char *A = (const char *)host(a), *B = (const char *)host(b);
    return strcmp(A ? A : "", B ? B : "");
}
static uint32_t wrap_malloc(uint32_t n)
{
    uint32_t sz = n ? n : 1;
    uint32_t raw = halloc(sz + 16u);
    if (!raw) return 0;
    uint8_t *h = host(raw);
    if (h) memcpy(h, &sz, 4);
    return raw + 16u;
}
static void wrap_free(uint32_t p) { (void)p; }
static uint32_t wrap_calloc(uint32_t n, uint32_t sz)
{
    uint64_t b = (uint64_t)n * sz;
    if (b > 0x4000000ull) return 0;
    uint32_t p = wrap_malloc((uint32_t)b);
    if (p && b) memset(host(p), 0, (size_t)b);
    return p;
}
static int wrap_memcmp(uint32_t a, uint32_t b, uint32_t n)
{
    const uint8_t *A = host(a), *B = host(b);
    return (A && B) ? memcmp(A, B, n) : 0;
}
static void wrap_abort(void) { tl_log_line("a32: abort()"); CPU.r[R_PC] = SENTINEL; }
static int wrap_log(int prio, uint32_t tag, uint32_t msg)
{
    (void)prio;
    tl_log_line("a32: %s: %s", host(tag) ? (char *)host(tag) : "?", host(msg) ? (char *)host(msg) : "");
    return 0;
}
static uint32_t wrap_ok(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { (void)a; (void)b; (void)c; (void)d; return 0; }
static uint32_t wrap_aeabi_atexit(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { (void)a; (void)b; (void)c; (void)d; return 0; }
static uint32_t wrap_uidiv(uint32_t n, uint32_t d, uint32_t a, uint32_t b) { (void)a; (void)b; return d ? n / d : 0; }
static uint32_t wrap_uidivmod(uint32_t n, uint32_t d, uint32_t a, uint32_t b)
{
    (void)a; (void)b;
    if (!d) { CPU.r[1] = 0; return 0; }
    CPU.r[1] = n % d;
    return n / d;
}
static uint32_t wrap_idiv(uint32_t n, uint32_t d, uint32_t a, uint32_t b)
{
    (void)a; (void)b;
    if (!d) return 0;
    return (uint32_t)((int32_t)n / (int32_t)d);
}
static uint32_t wrap_idivmod(uint32_t n, uint32_t d, uint32_t a, uint32_t b)
{
    (void)a; (void)b;
    if (!d) { CPU.r[1] = 0; return 0; }
    CPU.r[1] = (uint32_t)((int32_t)n % (int32_t)d);
    return (uint32_t)((int32_t)n / (int32_t)d);
}
static uint32_t wrap_uldivmod(uint32_t nlo, uint32_t nhi, uint32_t dlo, uint32_t dhi)
{
    uint64_t n = ((uint64_t)nhi << 32) | nlo, d = ((uint64_t)dhi << 32) | dlo;
    uint64_t q = d ? n / d : 0, r = d ? n % d : 0;
    CPU.r[1] = (uint32_t)(q >> 32);
    CPU.r[2] = (uint32_t)r;
    CPU.r[3] = (uint32_t)(r >> 32);
    return (uint32_t)q;
}
static uint32_t wrap_memclr(uint32_t d, uint32_t n, uint32_t a, uint32_t b)
{
    (void)a; (void)b; wrap_memset(d, 0, n); return d;
}
static uint32_t wrap_aeabi_memset(uint32_t d, uint32_t n, uint32_t c, uint32_t a)
{
    (void)a; wrap_memset(d, c, n); return d;
}
static uint32_t wrap_strcpy(uint32_t d, uint32_t s, uint32_t a, uint32_t b)
{
    (void)a; (void)b;
    char *D = (char *)host(d); const char *S = (const char *)host(s);
    if (D && S) strcpy(D, S);
    return d;
}
static uint32_t wrap_strncpy(uint32_t d, uint32_t s, uint32_t n, uint32_t a)
{
    (void)a;
    char *D = (char *)host(d); const char *S = (const char *)host(s);
    if (D && S) strncpy(D, S, n);
    return d;
}
static uint32_t wrap_strncmp(uint32_t a, uint32_t b, uint32_t n, uint32_t x)
{
    (void)x;
    const char *A = (const char *)host(a), *B = (const char *)host(b);
    return (uint32_t)strncmp(A ? A : "", B ? B : "", n);
}
static uint32_t wrap_realloc(uint32_t p, uint32_t n, uint32_t a, uint32_t b)
{
    (void)a; (void)b;
    if (!p) return wrap_malloc(n);
    if (!n) return 0;
    uint32_t old_sz = 0;
    uint8_t *hdr = (p >= GHEAP + 16u) ? host(p - 16u) : NULL;
    if (hdr) memcpy(&old_sz, hdr, 4);
    if (old_sz >= n && old_sz < 0x4000000u) return p;
    uint32_t np = wrap_malloc(n);
    if (np && old_sz > 0 && old_sz < 0x4000000u) {
        uint8_t *D = host(np), *S = host(p);
        uint32_t cp = old_sz < n ? old_sz : n;
        if (D && S) memcpy(D, S, cp);
    }
    return np;
}
static uint32_t wrap_pipe(uint32_t out, uint32_t a, uint32_t b, uint32_t c)
{
    (void)a; (void)b; (void)c;
    int fd[2];
    if (pipe(fd) != 0) return (uint32_t)-1;
    uint32_t *o = (uint32_t *)host(out);
    if (o) { o[0] = (uint32_t)fd[0]; o[1] = (uint32_t)fd[1]; }
    return 0;
}
static uint32_t wrap_close(uint32_t fd, uint32_t a, uint32_t b, uint32_t c)
{ (void)a; (void)b; (void)c; return (uint32_t)close((int)fd); }
static uint32_t wrap_read(uint32_t fd, uint32_t buf, uint32_t n, uint32_t a)
{
    (void)a;
    uint8_t *p = host(buf);
    return p ? (uint32_t)read((int)fd, p, n) : (uint32_t)-1;
}
static uint32_t wrap_write(uint32_t fd, uint32_t buf, uint32_t n, uint32_t a)
{
    (void)a;
    uint8_t *p = host(buf);
    return p ? (uint32_t)write((int)fd, p, n) : (uint32_t)-1;
}
static uint32_t wrap_fcntl(uint32_t fd, uint32_t cmd, uint32_t arg, uint32_t a)
{
    (void)a;
    return (uint32_t)fcntl((int)fd, (int)cmd, (long)arg);
}

typedef struct { uint32_t pc, arg; } a32_tramp;
static void *a32_thread(void *p);

static uint32_t wrap_pthread_create(uint32_t thr, uint32_t attr, uint32_t start, uint32_t arg)
{
    (void)attr;
    a32_tramp *t = calloc(1, sizeof(*t));
    t->pc = start; t->arg = arg;
    pthread_t pt;
    if (pthread_create(&pt, NULL, a32_thread, t) != 0) { free(t); return 1; }
    uint32_t id = tl_a32_intern_host((void *)pt);
    uint32_t *o = (uint32_t *)host(thr);
    if (o) *o = id;
    return 0;
}
static uint32_t wrap_mutex_init(uint32_t mu, uint32_t attr, uint32_t a, uint32_t b)
{
    (void)attr; (void)a; (void)b;
    pthread_mutex_t *m = calloc(1, sizeof(*m));
    pthread_mutex_init(m, NULL);
    uint32_t *o = (uint32_t *)host(mu);
    if (o) *o = tl_a32_intern_host(m);
    return 0;
}
static pthread_mutex_t *guest_mutex(uint32_t mu)
{
    uint32_t *o = (uint32_t *)host(mu);
    return o ? (pthread_mutex_t *)tl_a32_hostptr(*o) : NULL;
}
static uint32_t wrap_mutex_lock(uint32_t mu, uint32_t a, uint32_t b, uint32_t c)
{
    (void)a; (void)b; (void)c;
    pthread_mutex_t *m = guest_mutex(mu);
    return m ? (uint32_t)pthread_mutex_lock(m) : 0;
}
static uint32_t wrap_mutex_unlock(uint32_t mu, uint32_t a, uint32_t b, uint32_t c)
{
    (void)a; (void)b; (void)c;
    pthread_mutex_t *m = guest_mutex(mu);
    return m ? (uint32_t)pthread_mutex_unlock(m) : 0;
}
static uint32_t wrap_mutex_destroy(uint32_t mu, uint32_t a, uint32_t b, uint32_t c)
{ (void)mu; (void)a; (void)b; (void)c; return 0; }
static uint32_t wrap_cond_init(uint32_t cv, uint32_t attr, uint32_t a, uint32_t b)
{
    (void)attr; (void)a; (void)b;
    pthread_cond_t *c = calloc(1, sizeof(*c));
    pthread_cond_init(c, NULL);
    uint32_t *o = (uint32_t *)host(cv);
    if (o) *o = tl_a32_intern_host(c);
    return 0;
}
static pthread_cond_t *guest_cond(uint32_t cv)
{
    uint32_t *o = (uint32_t *)host(cv);
    return o ? (pthread_cond_t *)tl_a32_hostptr(*o) : NULL;
}
static uint32_t wrap_cond_signal(uint32_t cv, uint32_t a, uint32_t b, uint32_t c)
{
    (void)a; (void)b; (void)c;
    pthread_cond_t *x = guest_cond(cv);
    return x ? (uint32_t)pthread_cond_signal(x) : 0;
}
static uint32_t wrap_cond_broadcast(uint32_t cv, uint32_t a, uint32_t b, uint32_t c)
{
    (void)a; (void)b; (void)c;
    pthread_cond_t *x = guest_cond(cv);
    return x ? (uint32_t)pthread_cond_broadcast(x) : 0;
}
static uint32_t wrap_cond_wait(uint32_t cv, uint32_t mu, uint32_t a, uint32_t b)
{
    (void)a; (void)b;
    pthread_cond_t *x = guest_cond(cv);
    pthread_mutex_t *m = guest_mutex(mu);
    if (!x || !m) return 0;
    int depth = Gdepth;
    Gdepth = 0;
    pthread_mutex_unlock(&Glk);
    int r = pthread_cond_wait(x, m);
    pthread_mutex_lock(&Glk);
    Gdepth = depth;
    return (uint32_t)r;
}
static uint32_t wrap_attr_init(uint32_t attr, uint32_t a, uint32_t b, uint32_t c)
{
    (void)a; (void)b; (void)c;
    uint32_t *o = (uint32_t *)host(attr);
    if (o) memset(o, 0, 36);
    return 0;
}
static uint32_t wrap_attr_set(uint32_t attr, uint32_t v, uint32_t a, uint32_t b) { (void)attr; (void)v; (void)a; (void)b; return 0; }
static uint32_t wrap_self(uint32_t a, uint32_t b, uint32_t c, uint32_t d)
{
    (void)a; (void)b; (void)c; (void)d;
    return tl_a32_intern_host((void *)pthread_self());
}
static uint32_t wrap_pthread_once(uint32_t once, uint32_t fn, uint32_t a, uint32_t b)
{
    (void)a; (void)b;
    uint32_t *o = (uint32_t *)host(once);
    if (!o || *o) return 0;
    *o = 1;
    if (fn) a32_call_inner(fn, 0, 0, 0, 0);
    return 0;
}

static uint32_t wrap_looper_prepare(uint32_t opts, uint32_t a, uint32_t b, uint32_t c)
{
    (void)a; (void)b; (void)c;
    void *(*prep)(int) = tl_bionic_find("ALooper_prepare");
    void *l = prep ? prep((int)opts) : NULL;
    return tl_a32_intern_host(l);
}
static uint32_t wrap_looper_addfd(uint32_t lo, uint32_t fd, uint32_t ident, uint32_t events)
{
    int (*add)(void *, int, int, int, void *, void *) = tl_bionic_find("ALooper_addFd");
    void *l = tl_a32_hostptr(lo);
    /* glue passes callback = NULL and a guest source pointer as data; pollAll returns the ident */
    uint32_t data = load32(CPU.r[R_SP] + 4);
    return add && l ? (uint32_t)add(l, (int)fd, (int)ident, (int)events, NULL, (void *)(uintptr_t)data) : -1u;
}
static uint32_t wrap_looper_poll(uint32_t timeout, uint32_t out_fd, uint32_t out_ev, uint32_t out_data)
{
    int (*poll)(int, int *, int *, void **) = tl_bionic_find("ALooper_pollAll");
    int fd = 0, ev = 0; void *data = NULL;
    int r = poll ? poll((int)timeout, &fd, &ev, &data) : -1;
    uint32_t *a = (uint32_t *)host(out_fd); if (a) *a = (uint32_t)fd;
    uint32_t *b = (uint32_t *)host(out_ev); if (b) *b = (uint32_t)ev;
    uint32_t *c = (uint32_t *)host(out_data); if (c) *c = (uint32_t)(uintptr_t)data;
    return (uint32_t)r;
}
static uint32_t wrap_asset_open(uint32_t am, uint32_t name, uint32_t mode, uint32_t a)
{
    (void)a;
    void *(*open)(void *, const char *, int) = tl_bionic_find("AAssetManager_open");
    const char *n = (const char *)host(name);
    void *mgr = tl_a32_hostptr(am);
    if (!mgr) mgr = tl_bionic_find("AAssetManager_fromJava") ? ((void *(*)(void *, void *))tl_bionic_find("AAssetManager_fromJava"))(tl_jni_env(), NULL) : NULL;
    void *asset = open && n ? open(mgr, n, (int)mode) : NULL;
    return tl_a32_intern_host(asset);
}
static uint32_t wrap_asset_read(uint32_t ast, uint32_t buf, uint32_t n, uint32_t a)
{
    (void)a;
    int (*rd)(void *, void *, size_t) = tl_bionic_find("AAsset_read");
    uint8_t *p = host(buf);
    void *h = tl_a32_hostptr(ast);
    return rd && h && p ? (uint32_t)rd(h, p, n) : 0;
}
static uint32_t wrap_asset_close(uint32_t ast, uint32_t a, uint32_t b, uint32_t c)
{
    (void)a; (void)b; (void)c;
    void (*cl)(void *) = tl_bionic_find("AAsset_close");
    void *h = tl_a32_hostptr(ast);
    if (cl && h) cl(h);
    return 0;
}
static uint32_t wrap_asset_len(uint32_t ast, uint32_t a, uint32_t b, uint32_t c)
{
    (void)a; (void)b; (void)c;
    off_t (*ln)(void *) = tl_bionic_find("AAsset_getLength");
    void *h = tl_a32_hostptr(ast);
    return ln && h ? (uint32_t)ln(h) : 0;
}
static uint32_t wrap_egl(const char *name, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3)
{
    void *fn = tl_egl_resolve(name);
    if (!fn) fn = tl_bionic_find(name);
    if (!fn) { tl_log_line("a32: egl %s missing", name); return 0; }
    if (!strcmp(name, "eglGetDisplay")) {
        void *d = ((void *(*)(void *))fn)((void *)(uintptr_t)r0);
        return tl_a32_intern_host(d);
    }
    if (!strcmp(name, "eglInitialize")) {
        int (*f)(void *, int32_t *, int32_t *) = fn;
        return (uint32_t)f(tl_a32_hostptr(r0), (int32_t *)host(r1), (int32_t *)host(r2));
    }
    if (!strcmp(name, "eglChooseConfig")) {
        int (*f)(void *, const int *, void *, int, int *) = fn;
        void *cfg = NULL;
        int n = 0;
        int ok = f(tl_a32_hostptr(r0), (const int *)host(r1), &cfg, 1, &n);
        uint32_t *out = (uint32_t *)host(r2); if (out && n) *out = tl_a32_intern_host(cfg);
        int32_t *num = (int32_t *)host(load32(CPU.r[R_SP])); if (num) *num = n;
        return (uint32_t)ok;
    }
    if (!strcmp(name, "eglCreateWindowSurface")) {
        void *(*f)(void *, void *, void *, const int *) = fn;
        void *s = f(tl_a32_hostptr(r0), tl_a32_hostptr(r1), tl_a32_hostptr(r2), (const int *)host(r3));
        return tl_a32_intern_host(s);
    }
    if (!strcmp(name, "eglCreateContext")) {
        void *(*f)(void *, void *, void *, const int *) = fn;
        void *s = f(tl_a32_hostptr(r0), tl_a32_hostptr(r1), tl_a32_hostptr(r2), (const int *)host(r3));
        return tl_a32_intern_host(s);
    }
    if (!strcmp(name, "eglMakeCurrent")) {
        int (*f)(void *, void *, void *, void *) = fn;
        uint32_t ctx = load32(CPU.r[R_SP]);
        return (uint32_t)f(tl_a32_hostptr(r0), tl_a32_hostptr(r1), tl_a32_hostptr(r2), tl_a32_hostptr(ctx));
    }
    if (!strcmp(name, "eglSwapBuffers") || !strcmp(name, "eglDestroySurface") || !strcmp(name, "eglDestroyContext")) {
        int (*f)(void *, void *) = fn;
        return (uint32_t)f(tl_a32_hostptr(r0), tl_a32_hostptr(r1));
    }
    if (!strcmp(name, "eglGetProcAddress")) {
        const char *n = (const char *)host(r0);
        void *p = n ? ((void *(*)(const char *))fn)(n) : NULL;
        return tl_a32_intern_host(p);
    }
    typedef uint32_t (*f3)(uint32_t, uint32_t, uint32_t);
    return ((f3)fn)(r0, r1, r2);
}


/* ------------------------------------------------------------------ extended shims (GLES2 / libm / zlib / libc) */

static inline float u32_f32(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f32_u32(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline double u64_f64(uint32_t lo, uint32_t hi) { uint64_t u = ((uint64_t)hi << 32) | lo; double d; memcpy(&d, &u, 8); return d; }
static inline uint32_t ret_f64(double d) { uint64_t u; memcpy(&u, &d, 8); CPU.r[1] = (uint32_t)(u >> 32); return (uint32_t)u; }
static inline uint32_t stk(int idx) { return load32(CPU.r[R_SP] + (uint32_t)idx * 4u); }

/* Guest data globals: __errno, _ctype_, _tolower_tab_, _toupper_tab_, __sF, __stack_chk_guard */
/* guest globals declared at top */

static void init_guest_globals(void)
{
    if (G_errno_va) return;
    G_errno_va = halloc(16);
    G_guard_va = halloc(16);
    if (G_guard_va) { uint32_t g = 0x5A3C96A5u; memcpy(host(G_guard_va), &g, 4); }
    /* Android bionic _ctype_ (257 bytes: index -1..255, pointer points to element 0) */
    uint32_t ct = halloc(260);
    if (ct) {
        uint8_t *p = host(ct);
        p[0] = 0;
        for (int i = 0; i < 256; i++) {
            uint8_t f = 0;
            if (isupper(i)) f |= 0x01;
            if (islower(i)) f |= 0x02;
            if (isdigit(i)) f |= 0x04;
            if (isspace(i)) f |= 0x08;
            if (ispunct(i)) f |= 0x10;
            if (iscntrl(i)) f |= 0x20;
            if (i == ' ')   f |= 0x40;
            if (isxdigit(i)) f |= 0x80;
            p[i + 1] = f;
        }
        G_ctype_va = ct + 1;
    }
    uint32_t tl = halloc(520);
    if (tl) {
        int16_t *p = (int16_t *)host(tl);
        p[0] = -1;
        for (int i = 0; i < 256; i++) p[i + 1] = (int16_t)tolower(i);
        G_tolower_va = tl + 2;
    }
    uint32_t tu = halloc(520);
    if (tu) {
        int16_t *p = (int16_t *)host(tu);
        p[0] = -1;
        for (int i = 0; i < 256; i++) p[i + 1] = (int16_t)toupper(i);
        G_toupper_va = tu + 2;
    }
    /* __sF: 3 slots * 84 bytes (Android 32-bit FILE size) */
    G_sf_va = halloc(256);
}

static void sync_errno(void)
{
    if (G_errno_va) { int32_t e = errno; memcpy(host(G_errno_va), &e, 4); }
}
static uint32_t wrap_errno_fn(uint32_t a, uint32_t b, uint32_t c, uint32_t d)
{ (void)a; (void)b; (void)c; (void)d; init_guest_globals(); return G_errno_va; }

/* FILE* guest handle mapping */
#define FILE_MAGIC_BASE 0x0F900000u
/* Gfiles declared at top */

static uint32_t file_to_guest(FILE *fp)
{
    if (!fp) return 0;
    if (fp == stdin)  return G_sf_va ? G_sf_va : (FILE_MAGIC_BASE + 1u * 16u);
    if (fp == stdout) return G_sf_va ? (G_sf_va + 84u) : (FILE_MAGIC_BASE + 2u * 16u);
    if (fp == stderr) return G_sf_va ? (G_sf_va + 168u) : (FILE_MAGIC_BASE + 3u * 16u);
    for (int i = 4; i < Gnfiles; i++) if (Gfiles[i] == fp) return FILE_MAGIC_BASE + (uint32_t)i * 16u;
    for (int i = 4; i < 512; i++) {
        if (!Gfiles[i]) {
            Gfiles[i] = fp;
            if (i >= Gnfiles) Gnfiles = i + 1;
            return FILE_MAGIC_BASE + (uint32_t)i * 16u;
        }
    }
    return 0;
}
static FILE *guest_to_file(uint32_t g)
{
    if (!g) return NULL;
    if (G_sf_va) {
        if (g == G_sf_va) return stdin;
        if (g == G_sf_va + 84u) return stdout;
        if (g == G_sf_va + 168u) return stderr;
    }
    if (g >= FILE_MAGIC_BASE && g < FILE_MAGIC_BASE + 512u * 16u) {
        uint32_t idx = (g - FILE_MAGIC_BASE) / 16u;
        if (idx == 1) return stdin;
        if (idx == 2) return stdout;
        if (idx == 3) return stderr;
        return Gfiles[idx];
    }
    return NULL;
}

static uint32_t wrap_fopen(uint32_t path, uint32_t mode, uint32_t a, uint32_t b)
{
    (void)a; (void)b;
    const char *p = (const char *)host(path), *m = (const char *)host(mode);
    if (!p || !m) return 0;
    FILE *fp = fopen(p, m);
    sync_errno();
    return file_to_guest(fp);
}
static uint32_t wrap_fdopen(uint32_t fd, uint32_t mode, uint32_t a, uint32_t b)
{
    (void)a; (void)b;
    const char *m = (const char *)host(mode);
    FILE *fp = m ? fdopen((int)fd, m) : NULL;
    sync_errno();
    return file_to_guest(fp);
}
static uint32_t wrap_fread(uint32_t ptr, uint32_t sz, uint32_t nm, uint32_t st)
{
    void *p = host(ptr); FILE *fp = guest_to_file(st);
    return (p && fp) ? (uint32_t)fread(p, sz, nm, fp) : 0;
}
static uint32_t wrap_fwrite(uint32_t ptr, uint32_t sz, uint32_t nm, uint32_t st)
{
    const void *p = host(ptr); FILE *fp = guest_to_file(st);
    return (p && fp) ? (uint32_t)fwrite(p, sz, nm, fp) : 0;
}
static uint32_t wrap_fseek(uint32_t st, uint32_t off, uint32_t wh, uint32_t a)
{
    (void)a; FILE *fp = guest_to_file(st);
    return fp ? (uint32_t)fseek(fp, (long)(int32_t)off, (int)wh) : (uint32_t)-1;
}
static uint32_t wrap_ftell(uint32_t st, uint32_t a, uint32_t b, uint32_t c)
{
    (void)a; (void)b; (void)c; FILE *fp = guest_to_file(st);
    return fp ? (uint32_t)ftell(fp) : (uint32_t)-1;
}
static uint32_t wrap_fclose(uint32_t st, uint32_t a, uint32_t b, uint32_t c)
{
    (void)a; (void)b; (void)c;
    FILE *fp = guest_to_file(st);
    if (!fp) return (uint32_t)-1;
    if (st >= FILE_MAGIC_BASE && st < FILE_MAGIC_BASE + 512u * 16u) {
        uint32_t idx = (st - FILE_MAGIC_BASE) / 16u;
        if (idx >= 4) Gfiles[idx] = NULL;
    }
    return (uint32_t)fclose(fp);
}
static uint32_t wrap_fflush(uint32_t st, uint32_t a, uint32_t b, uint32_t c)
{
    (void)a; (void)b; (void)c;
    if (!st) return (uint32_t)fflush(NULL);
    FILE *fp = guest_to_file(st);
    return fp ? (uint32_t)fflush(fp) : 0;
}
static uint32_t wrap_fgets(uint32_t buf, uint32_t n, uint32_t st, uint32_t a)
{
    (void)a; char *p = (char *)host(buf); FILE *fp = guest_to_file(st);
    return (p && fp && fgets(p, (int)n, fp)) ? buf : 0;
}
static uint32_t wrap_fputc(uint32_t ch, uint32_t st, uint32_t a, uint32_t b)
{
    (void)a; (void)b; FILE *fp = guest_to_file(st);
    return fp ? (uint32_t)fputc((int)ch, fp) : (uint32_t)EOF;
}
static uint32_t wrap_fputs(uint32_t s, uint32_t st, uint32_t a, uint32_t b)
{
    (void)a; (void)b; const char *p = (const char *)host(s); FILE *fp = guest_to_file(st);
    return (p && fp) ? (uint32_t)fputs(p, fp) : (uint32_t)EOF;
}
static uint32_t wrap_getc(uint32_t st, uint32_t a, uint32_t b, uint32_t c)
{
    (void)a; (void)b; (void)c; FILE *fp = guest_to_file(st);
    return fp ? (uint32_t)fgetc(fp) : (uint32_t)EOF;
}
static uint32_t wrap_ungetc(uint32_t ch, uint32_t st, uint32_t a, uint32_t b)
{
    (void)a; (void)b; FILE *fp = guest_to_file(st);
    return fp ? (uint32_t)ungetc((int)ch, fp) : (uint32_t)EOF;
}
static uint32_t wrap_putchar(uint32_t ch, uint32_t a, uint32_t b, uint32_t c)
{ (void)a; (void)b; (void)c; return (uint32_t)putchar((int)ch); }

/* 32-bit guest printf/snprintf formatter */
typedef struct {
    int use_va;
    uint32_t va_addr;
    int reg_idx; /* next arg index: 0..3 in r0..r3, >=4 on stack */
} a32_vargs;

static uint32_t varg_u32(a32_vargs *va)
{
    if (va->use_va) {
        uint32_t v = load32(va->va_addr);
        va->va_addr += 4;
        return v;
    }
    int idx = va->reg_idx++;
    if (idx < 4) return CPU.r[idx];
    return load32(CPU.r[R_SP] + (uint32_t)(idx - 4) * 4u);
}
static uint64_t varg_u64(a32_vargs *va)
{
    /* ARM EABI aligns 64-bit variadics to 8-byte boundary */
    if (va->use_va) {
        if (va->va_addr & 4u) va->va_addr += 4;
        uint32_t lo = load32(va->va_addr), hi = load32(va->va_addr + 4);
        va->va_addr += 8;
        return ((uint64_t)hi << 32) | lo;
    }
    if (va->reg_idx & 1) va->reg_idx++;
    uint32_t lo = varg_u32(va);
    uint32_t hi = varg_u32(va);
    return ((uint64_t)hi << 32) | lo;
}

static int a32_format(char *out, size_t cap, const char *fmt, a32_vargs *va)
{
    if (!fmt) { if (out && cap) out[0] = 0; return 0; }
    size_t pos = 0;
    const char *p = fmt;
    while (*p) {
        if (*p != '%') {
            if (out && pos + 1 < cap) out[pos] = *p;
            pos++; p++; continue;
        }
        const char *spec_start = p++;
        if (*p == '%') {
            if (out && pos + 1 < cap) out[pos] = '%';
            pos++; p++; continue;
        }
        /* flags */
        while (*p == '-' || *p == '+' || *p == ' ' || *p == '#' || *p == '0') p++;
        int dyn_w = -1, dyn_p = -1;
        if (*p == '*') { dyn_w = (int)varg_u32(va); p++; }
        else while (isdigit((unsigned char)*p)) p++;
        if (*p == '.') {
            p++;
            if (*p == '*') { dyn_p = (int)varg_u32(va); p++; }
            else while (isdigit((unsigned char)*p)) p++;
        }
        int is_ll = 0;
        if (*p == 'l') { p++; if (*p == 'l') { is_ll = 1; p++; } }
        else if (*p == 'h') { p++; if (*p == 'h') p++; }
        else if (*p == 'z' || *p == 't') p++;
        else if (*p == 'j') { is_ll = 1; p++; }
        char conv = *p;
        if (!conv) break;
        p++;
        char spec[64];
        size_t slen = (size_t)(p - spec_start);
        if (slen >= sizeof(spec)) slen = sizeof(spec) - 1;
        memcpy(spec, spec_start, slen);
        spec[slen] = 0;

        char tmp[512];
        int n = 0;
        if (conv == 's') {
            uint32_t s_va = varg_u32(va);
            const char *s = s_va ? (const char *)host(s_va) : "(null)";
            if (!s) s = "(null)";
            if (dyn_w >= 0 && dyn_p >= 0) n = snprintf(tmp, sizeof(tmp), spec, dyn_w, dyn_p, s);
            else if (dyn_w >= 0) n = snprintf(tmp, sizeof(tmp), spec, dyn_w, s);
            else if (dyn_p >= 0) n = snprintf(tmp, sizeof(tmp), spec, dyn_p, s);
            else n = snprintf(tmp, sizeof(tmp), spec, s);
        } else if (conv == 'f' || conv == 'F' || conv == 'e' || conv == 'E' || conv == 'g' || conv == 'G' || conv == 'a' || conv == 'A') {
            uint64_t bits = varg_u64(va);
            double d; memcpy(&d, &bits, 8);
            if (dyn_w >= 0 && dyn_p >= 0) n = snprintf(tmp, sizeof(tmp), spec, dyn_w, dyn_p, d);
            else if (dyn_w >= 0) n = snprintf(tmp, sizeof(tmp), spec, dyn_w, d);
            else if (dyn_p >= 0) n = snprintf(tmp, sizeof(tmp), spec, dyn_p, d);
            else n = snprintf(tmp, sizeof(tmp), spec, d);
        } else if (conv == 'p') {
            uint32_t v = varg_u32(va);
            n = snprintf(tmp, sizeof(tmp), spec, (void *)(uintptr_t)v);
        } else if (is_ll) {
            uint64_t v = varg_u64(va);
            if (dyn_w >= 0 && dyn_p >= 0) n = snprintf(tmp, sizeof(tmp), spec, dyn_w, dyn_p, v);
            else if (dyn_w >= 0) n = snprintf(tmp, sizeof(tmp), spec, dyn_w, v);
            else if (dyn_p >= 0) n = snprintf(tmp, sizeof(tmp), spec, dyn_p, v);
            else n = snprintf(tmp, sizeof(tmp), spec, v);
        } else if (conv == 'd' || conv == 'i') {
            int32_t v = (int32_t)varg_u32(va);
            if (dyn_w >= 0 && dyn_p >= 0) n = snprintf(tmp, sizeof(tmp), spec, dyn_w, dyn_p, v);
            else if (dyn_w >= 0) n = snprintf(tmp, sizeof(tmp), spec, dyn_w, v);
            else if (dyn_p >= 0) n = snprintf(tmp, sizeof(tmp), spec, dyn_p, v);
            else n = snprintf(tmp, sizeof(tmp), spec, v);
        } else {
            uint32_t v = varg_u32(va);
            if (dyn_w >= 0 && dyn_p >= 0) n = snprintf(tmp, sizeof(tmp), spec, dyn_w, dyn_p, v);
            else if (dyn_w >= 0) n = snprintf(tmp, sizeof(tmp), spec, dyn_w, v);
            else if (dyn_p >= 0) n = snprintf(tmp, sizeof(tmp), spec, dyn_p, v);
            else n = snprintf(tmp, sizeof(tmp), spec, v);
        }
        if (n < 0) n = 0;
        size_t cn = (size_t)n;
        if (cn >= sizeof(tmp)) cn = sizeof(tmp) - 1;
        if (out && pos + 1 < cap) {
            size_t avail = cap - 1 - pos;
            size_t cp = cn < avail ? cn : avail;
            memcpy(out + pos, tmp, cp);
        }
        pos += (size_t)n;
    }
    if (out && cap) out[pos < cap ? pos : cap - 1] = 0;
    return (int)pos;
}

static uint32_t wrap_snprintf(uint32_t buf, uint32_t cap, uint32_t fmt, uint32_t a)
{
    (void)a;
    a32_vargs va = { .use_va = 0, .va_addr = 0, .reg_idx = 3 };
    return (uint32_t)a32_format((char *)host(buf), cap, (const char *)host(fmt), &va);
}
static uint32_t wrap_vsnprintf(uint32_t buf, uint32_t cap, uint32_t fmt, uint32_t ap)
{
    a32_vargs va = { .use_va = 1, .va_addr = ap, .reg_idx = 0 };
    return (uint32_t)a32_format((char *)host(buf), cap, (const char *)host(fmt), &va);
}
static uint32_t wrap_sprintf(uint32_t buf, uint32_t fmt, uint32_t a, uint32_t b)
{
    (void)a; (void)b;
    a32_vargs va = { .use_va = 0, .va_addr = 0, .reg_idx = 2 };
    return (uint32_t)a32_format((char *)host(buf), 65536, (const char *)host(fmt), &va);
}
static uint32_t wrap_vsprintf(uint32_t buf, uint32_t fmt, uint32_t ap, uint32_t a)
{
    (void)a;
    a32_vargs va = { .use_va = 1, .va_addr = ap, .reg_idx = 0 };
    return (uint32_t)a32_format((char *)host(buf), 65536, (const char *)host(fmt), &va);
}
static uint32_t wrap_printf(uint32_t fmt, uint32_t a, uint32_t b, uint32_t c)
{
    (void)a; (void)b; (void)c;
    char tmp[1024];
    a32_vargs va = { .use_va = 0, .va_addr = 0, .reg_idx = 1 };
    int n = a32_format(tmp, sizeof(tmp), (const char *)host(fmt), &va);
    return (uint32_t)n;
}
static uint32_t wrap_fprintf(uint32_t st, uint32_t fmt, uint32_t a, uint32_t b)
{
    (void)a; (void)b;
    char tmp[1024];
    a32_vargs va = { .use_va = 0, .va_addr = 0, .reg_idx = 2 };
    int n = a32_format(tmp, sizeof(tmp), (const char *)host(fmt), &va);
    FILE *fp = guest_to_file(st);
    if (fp && fp != stdout && fp != stderr && n > 0) fwrite(tmp, 1, (size_t)n < sizeof(tmp) ? (size_t)n : sizeof(tmp) - 1, fp);
    return (uint32_t)n;
}
static uint32_t wrap_vfprintf(uint32_t st, uint32_t fmt, uint32_t ap, uint32_t a)
{
    (void)a;
    char tmp[1024];
    a32_vargs va = { .use_va = 1, .va_addr = ap, .reg_idx = 0 };
    int n = a32_format(tmp, sizeof(tmp), (const char *)host(fmt), &va);
    FILE *fp = guest_to_file(st);
    if (fp && fp != stdout && fp != stderr && n > 0) fwrite(tmp, 1, (size_t)n < sizeof(tmp) ? (size_t)n : sizeof(tmp) - 1, fp);
    return (uint32_t)n;
}

/* Time functions */
static uint32_t wrap_gettimeofday(uint32_t tv_va, uint32_t tz_va, uint32_t a, uint32_t b)
{
    (void)tz_va; (void)a; (void)b;
    struct timeval tv;
    if (gettimeofday(&tv, NULL) != 0) { sync_errno(); return (uint32_t)-1; }
    int32_t *p = (int32_t *)host(tv_va);
    if (p) { p[0] = (int32_t)tv.tv_sec; p[1] = (int32_t)tv.tv_usec; }
    return 0;
}
static uint32_t wrap_clock_gettime(uint32_t clk, uint32_t ts_va, uint32_t a, uint32_t b)
{
    (void)a; (void)b;
    struct timespec ts;
    clockid_t id = (clk == 1) ? CLOCK_MONOTONIC : CLOCK_REALTIME;
    if (clock_gettime(id, &ts) != 0) { sync_errno(); return (uint32_t)-1; }
    int32_t *p = (int32_t *)host(ts_va);
    if (p) { p[0] = (int32_t)ts.tv_sec; p[1] = (int32_t)ts.tv_nsec; }
    return 0;
}
static uint32_t wrap_time(uint32_t out_va, uint32_t a, uint32_t b, uint32_t c)
{
    (void)a; (void)b; (void)c;
    time_t t = time(NULL);
    int32_t *p = (int32_t *)host(out_va);
    if (p) *p = (int32_t)t;
    return (uint32_t)t;
}
static uint32_t wrap_usleep(uint32_t us, uint32_t a, uint32_t b, uint32_t c)
{ (void)a; (void)b; (void)c; return (uint32_t)usleep(us); }
static uint32_t wrap_sleep(uint32_t s, uint32_t a, uint32_t b, uint32_t c)
{ (void)a; (void)b; (void)c; return (uint32_t)sleep(s); }
static uint32_t wrap_nanosleep(uint32_t req_va, uint32_t rem_va, uint32_t a, uint32_t b)
{
    (void)a; (void)b;
    int32_t *r = (int32_t *)host(req_va);
    if (!r) return (uint32_t)-1;
    struct timespec req = { r[0], r[1] }, rem = { 0, 0 };
    int rc = nanosleep(&req, rem_va ? &rem : NULL);
    int32_t *rm = (int32_t *)host(rem_va);
    if (rm) { rm[0] = (int32_t)rem.tv_sec; rm[1] = (int32_t)rem.tv_nsec; }
    return (uint32_t)rc;
}

/* String / stdlib / filesystem helpers */
static uint32_t wrap_strchr(uint32_t s, uint32_t c, uint32_t a, uint32_t b)
{
    (void)a; (void)b;
    const char *p = (const char *)host(s); if (!p) return 0;
    const char *r = strchr(p, (int)c);
    return r ? s + (uint32_t)(r - p) : 0;
}
static uint32_t wrap_strrchr(uint32_t s, uint32_t c, uint32_t a, uint32_t b)
{
    (void)a; (void)b;
    const char *p = (const char *)host(s); if (!p) return 0;
    const char *r = strrchr(p, (int)c);
    return r ? s + (uint32_t)(r - p) : 0;
}
static uint32_t wrap_strstr(uint32_t h, uint32_t n, uint32_t a, uint32_t b)
{
    (void)a; (void)b;
    const char *H = (const char *)host(h), *N = (const char *)host(n);
    if (!H || !N) return 0;
    const char *r = strstr(H, N);
    return r ? h + (uint32_t)(r - H) : 0;
}
static uint32_t wrap_strpbrk(uint32_t s, uint32_t acc, uint32_t a, uint32_t b)
{
    (void)a; (void)b;
    const char *S = (const char *)host(s), *A = (const char *)host(acc);
    if (!S || !A) return 0;
    const char *r = strpbrk(S, A);
    return r ? s + (uint32_t)(r - S) : 0;
}
static uint32_t wrap_strdup(uint32_t s, uint32_t a, uint32_t b, uint32_t c)
{
    (void)a; (void)b; (void)c;
    const char *S = (const char *)host(s); if (!S) return 0;
    uint32_t n = (uint32_t)strlen(S) + 1u;
    uint32_t p = wrap_malloc(n);
    if (p) memcpy(host(p), S, n);
    return p;
}
static uint32_t wrap_strcat(uint32_t d, uint32_t s, uint32_t a, uint32_t b)
{
    (void)a; (void)b;
    char *D = (char *)host(d); const char *S = (const char *)host(s);
    if (D && S) strcat(D, S);
    return d;
}
static uint32_t wrap_strncat(uint32_t d, uint32_t s, uint32_t n, uint32_t a)
{
    (void)a;
    char *D = (char *)host(d); const char *S = (const char *)host(s);
    if (D && S) strncat(D, S, n);
    return d;
}
static uint32_t wrap_strlcat(uint32_t d, uint32_t s, uint32_t sz, uint32_t a)
{
    (void)a;
    char *D = (char *)host(d); const char *S = (const char *)host(s);
    if (!D || !S) return 0;
    size_t dlen = strnlen(D, sz), slen = strlen(S);
    if (dlen == sz) return (uint32_t)(sz + slen);
    size_t cp = sz - dlen - 1;
    if (slen < cp) cp = slen;
    memcpy(D + dlen, S, cp);
    D[dlen + cp] = 0;
    return (uint32_t)(dlen + slen);
}
static uint32_t wrap_strcasecmp(uint32_t a, uint32_t b, uint32_t c, uint32_t d)
{
    (void)c; (void)d;
    const char *A = (const char *)host(a), *B = (const char *)host(b);
    return (uint32_t)strcasecmp(A ? A : "", B ? B : "");
}
static uint32_t wrap_strncasecmp(uint32_t a, uint32_t b, uint32_t n, uint32_t d)
{
    (void)d;
    const char *A = (const char *)host(a), *B = (const char *)host(b);
    return (uint32_t)strncasecmp(A ? A : "", B ? B : "", n);
}
static uint32_t wrap_memchr(uint32_t s, uint32_t c, uint32_t n, uint32_t a)
{
    (void)a;
    const uint8_t *p = host(s); if (!p) return 0;
    const uint8_t *r = memchr(p, (int)c, n);
    return r ? s + (uint32_t)(r - p) : 0;
}
static uint32_t wrap_memrchr(uint32_t s, uint32_t c, uint32_t n, uint32_t a)
{
    (void)a;
    const uint8_t *p = host(s); if (!p) return 0;
    for (uint32_t i = n; i > 0; i--) if (p[i - 1] == (uint8_t)c) return s + i - 1;
    return 0;
}
static uint32_t wrap_atoi(uint32_t s, uint32_t a, uint32_t b, uint32_t c)
{ (void)a; (void)b; (void)c; const char *p = (const char *)host(s); return p ? (uint32_t)atoi(p) : 0; }
static uint32_t wrap_strtol(uint32_t s, uint32_t ep, uint32_t base, uint32_t a)
{
    (void)a; const char *p = (const char *)host(s); if (!p) return 0;
    char *end = NULL; long r = strtol(p, &end, (int)base);
    uint32_t *e = (uint32_t *)host(ep); if (e && end) *e = s + (uint32_t)(end - p);
    return (uint32_t)r;
}
static uint32_t wrap_strtoul(uint32_t s, uint32_t ep, uint32_t base, uint32_t a)
{
    (void)a; const char *p = (const char *)host(s); if (!p) return 0;
    char *end = NULL; unsigned long r = strtoul(p, &end, (int)base);
    uint32_t *e = (uint32_t *)host(ep); if (e && end) *e = s + (uint32_t)(end - p);
    return (uint32_t)r;
}
static uint32_t wrap_strtoll(uint32_t s, uint32_t ep, uint32_t base, uint32_t a)
{
    (void)a; const char *p = (const char *)host(s); if (!p) { CPU.r[1] = 0; return 0; }
    char *end = NULL; long long r = strtoll(p, &end, (int)base);
    uint32_t *e = (uint32_t *)host(ep); if (e && end) *e = s + (uint32_t)(end - p);
    CPU.r[1] = (uint32_t)((uint64_t)r >> 32);
    return (uint32_t)(uint64_t)r;
}
static uint32_t wrap_strtoull(uint32_t s, uint32_t ep, uint32_t base, uint32_t a)
{
    (void)a; const char *p = (const char *)host(s); if (!p) { CPU.r[1] = 0; return 0; }
    char *end = NULL; unsigned long long r = strtoull(p, &end, (int)base);
    uint32_t *e = (uint32_t *)host(ep); if (e && end) *e = s + (uint32_t)(end - p);
    CPU.r[1] = (uint32_t)((uint64_t)r >> 32);
    return (uint32_t)(uint64_t)r;
}
static uint32_t wrap_strtod(uint32_t s, uint32_t ep, uint32_t a, uint32_t b)
{
    (void)a; (void)b; const char *p = (const char *)host(s); if (!p) return ret_f64(0.0);
    char *end = NULL; double r = strtod(p, &end);
    uint32_t *e = (uint32_t *)host(ep); if (e && end) *e = s + (uint32_t)(end - p);
    return ret_f64(r);
}
static uint32_t wrap_tolower(uint32_t c, uint32_t a, uint32_t b, uint32_t d)
{ (void)a; (void)b; (void)d; return (uint32_t)tolower((int)c); }
static uint32_t wrap_lrand48(uint32_t a, uint32_t b, uint32_t c, uint32_t d)
{ (void)a; (void)b; (void)c; (void)d; return (uint32_t)lrand48(); }
static uint32_t wrap_srand48(uint32_t s, uint32_t a, uint32_t b, uint32_t c)
{ (void)a; (void)b; (void)c; srand48((long)s); return 0; }
static uint32_t wrap_getenv(uint32_t nm, uint32_t a, uint32_t b, uint32_t c)
{
    (void)a; (void)b; (void)c;
    const char *k = (const char *)host(nm);
    const char *v = k ? getenv(k) : NULL;
    if (!v) return 0;
    uint32_t n = (uint32_t)strlen(v) + 1u;
    uint32_t p = halloc(n);
    if (p) memcpy(host(p), v, n);
    return p;
}
static uint32_t wrap_getcwd(uint32_t buf, uint32_t sz, uint32_t a, uint32_t b)
{
    (void)a; (void)b; char *p = (char *)host(buf);
    return (p && getcwd(p, sz)) ? buf : 0;
}
static uint32_t wrap_access(uint32_t path, uint32_t mode, uint32_t a, uint32_t b)
{
    (void)a; (void)b; const char *p = (const char *)host(path);
    int r = p ? access(p, (int)mode) : -1; sync_errno(); return (uint32_t)r;
}
static uint32_t wrap_mkdir(uint32_t path, uint32_t mode, uint32_t a, uint32_t b)
{
    (void)a; (void)b; const char *p = (const char *)host(path);
    int r = p ? mkdir(p, (mode_t)mode) : -1; sync_errno(); return (uint32_t)r;
}
static uint32_t wrap_unlink(uint32_t path, uint32_t a, uint32_t b, uint32_t c)
{
    (void)a; (void)b; (void)c; const char *p = (const char *)host(path);
    int r = p ? unlink(p) : -1; sync_errno(); return (uint32_t)r;
}
static uint32_t wrap_rmdir(uint32_t path, uint32_t a, uint32_t b, uint32_t c)
{
    (void)a; (void)b; (void)c; const char *p = (const char *)host(path);
    int r = p ? rmdir(p) : -1; sync_errno(); return (uint32_t)r;
}
static uint32_t wrap_rename(uint32_t o, uint32_t n, uint32_t a, uint32_t b)
{
    (void)a; (void)b; const char *O = (const char *)host(o), *N = (const char *)host(n);
    int r = (O && N) ? rename(O, N) : -1; sync_errno(); return (uint32_t)r;
}
static uint32_t wrap_open(uint32_t path, uint32_t flags, uint32_t mode, uint32_t a)
{
    (void)a; const char *p = (const char *)host(path);
    if (!p) return (uint32_t)-1;
    int hf = (int)(flags & 3u);
    if (flags & 0100u) hf |= O_CREAT;
    if (flags & 0200u) hf |= O_EXCL;
    if (flags & 01000u) hf |= O_TRUNC;
    if (flags & 02000u) hf |= O_APPEND;
    int r = open(p, hf, (mode_t)mode);
    sync_errno();
    return (uint32_t)r;
}
static uint32_t wrap_lseek(uint32_t fd, uint32_t off, uint32_t wh, uint32_t a)
{ (void)a; off_t r = lseek((int)fd, (off_t)(int32_t)off, (int)wh); sync_errno(); return (uint32_t)r; }
static uint32_t wrap_getpid(uint32_t a, uint32_t b, uint32_t c, uint32_t d)
{ (void)a; (void)b; (void)c; (void)d; return (uint32_t)getpid(); }

static void write_android_stat32(uint32_t out_va, const struct stat *st)
{
    uint8_t *b = host(out_va);
    if (!b) return;
    memset(b, 0, 104);
    uint64_t dev = (uint64_t)st->st_dev; memcpy(b + 0, &dev, 8);
    uint32_t mode = (uint32_t)st->st_mode; memcpy(b + 16, &mode, 4);
    uint32_t nlink = (uint32_t)st->st_nlink; memcpy(b + 20, &nlink, 4);
    uint32_t uid = (uint32_t)st->st_uid; memcpy(b + 24, &uid, 4);
    uint32_t gid = (uint32_t)st->st_gid; memcpy(b + 28, &gid, 4);
    int64_t sz = (int64_t)st->st_size; memcpy(b + 48, &sz, 8);
    uint32_t at = (uint32_t)st->st_atime; memcpy(b + 72, &at, 4);
    uint32_t mt = (uint32_t)st->st_mtime; memcpy(b + 80, &mt, 4);
    uint32_t ct = (uint32_t)st->st_ctime; memcpy(b + 88, &ct, 4);
    uint64_t ino = (uint64_t)st->st_ino; memcpy(b + 96, &ino, 8);
}
static uint32_t wrap_stat(uint32_t path, uint32_t out, uint32_t a, uint32_t b)
{
    (void)a; (void)b; const char *p = (const char *)host(path);
    struct stat st; if (!p || stat(p, &st) != 0) { sync_errno(); return (uint32_t)-1; }
    write_android_stat32(out, &st); return 0;
}
static uint32_t wrap_lstat(uint32_t path, uint32_t out, uint32_t a, uint32_t b)
{
    (void)a; (void)b; const char *p = (const char *)host(path);
    struct stat st; if (!p || lstat(p, &st) != 0) { sync_errno(); return (uint32_t)-1; }
    write_android_stat32(out, &st); return 0;
}
static uint32_t wrap_fstat(uint32_t fd, uint32_t out, uint32_t a, uint32_t b)
{
    (void)a; (void)b; struct stat st;
    if (fstat((int)fd, &st) != 0) { sync_errno(); return (uint32_t)-1; }
    write_android_stat32(out, &st); return 0;
}
static uint32_t wrap_qsort(uint32_t base, uint32_t nm, uint32_t sz, uint32_t cmp)
{
    if (!base || nm < 2 || !sz || !cmp) return 0;
    uint8_t *tmp = malloc(sz);
    if (!tmp) return 0;
    /* Simple shell sort calling guest comparator safely */
    for (uint32_t gap = nm / 2; gap > 0; gap /= 2) {
        for (uint32_t i = gap; i < nm; i++) {
            uint32_t j = i;
            while (j >= gap) {
                uint32_t a = base + (j - gap) * sz, b = base + j * sz;
                if (a32_call_inner(cmp, a, b, 0, 0) <= 0) break;
                uint8_t *pa = host(a), *pb = host(b);
                if (pa && pb) { memcpy(tmp, pa, sz); memcpy(pa, pb, sz); memcpy(pb, tmp, sz); }
                j -= gap;
            }
        }
    }
    free(tmp);
    return 0;
}
static uint32_t wrap_bsearch(uint32_t key, uint32_t base, uint32_t nm, uint32_t sz)
{
    uint32_t cmp = stk(0);
    if (!key || !base || !nm || !sz || !cmp) return 0;
    uint32_t lo = 0, hi = nm;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        uint32_t elem = base + mid * sz;
        int32_t c = a32_call_inner(cmp, key, elem, 0, 0);
        if (c == 0) return elem;
        if (c < 0) hi = mid; else lo = mid + 1;
    }
    return 0;
}

/* libm softfp wrappers */
static uint32_t wrap_sinf(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { (void)b;(void)c;(void)d; return f32_u32(sinf(u32_f32(a))); }
static uint32_t wrap_cosf(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { (void)b;(void)c;(void)d; return f32_u32(cosf(u32_f32(a))); }
static uint32_t wrap_tanf(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { (void)b;(void)c;(void)d; return f32_u32(tanf(u32_f32(a))); }
static uint32_t wrap_asinf(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { (void)b;(void)c;(void)d; return f32_u32(asinf(u32_f32(a))); }
static uint32_t wrap_acosf(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { (void)b;(void)c;(void)d; return f32_u32(acosf(u32_f32(a))); }
static uint32_t wrap_atan2f(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { (void)c;(void)d; return f32_u32(atan2f(u32_f32(a), u32_f32(b))); }
static uint32_t wrap_sqrtf(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { (void)b;(void)c;(void)d; return f32_u32(sqrtf(u32_f32(a))); }
static uint32_t wrap_powf(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { (void)c;(void)d; return f32_u32(powf(u32_f32(a), u32_f32(b))); }
static uint32_t wrap_expf(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { (void)b;(void)c;(void)d; return f32_u32(expf(u32_f32(a))); }
static uint32_t wrap_logf(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { (void)b;(void)c;(void)d; return f32_u32(logf(u32_f32(a))); }
static uint32_t wrap_floorf(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { (void)b;(void)c;(void)d; return f32_u32(floorf(u32_f32(a))); }
static uint32_t wrap_ceilf(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { (void)b;(void)c;(void)d; return f32_u32(ceilf(u32_f32(a))); }
static uint32_t wrap_fmodf(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { (void)c;(void)d; return f32_u32(fmodf(u32_f32(a), u32_f32(b))); }
static uint32_t wrap_fabsf(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { (void)b;(void)c;(void)d; return f32_u32(fabsf(u32_f32(a))); }
static uint32_t wrap_sin(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { (void)c;(void)d; return ret_f64(sin(u64_f64(a, b))); }
static uint32_t wrap_cos(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { (void)c;(void)d; return ret_f64(cos(u64_f64(a, b))); }
static uint32_t wrap_tan(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { (void)c;(void)d; return ret_f64(tan(u64_f64(a, b))); }
static uint32_t wrap_asin(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { (void)c;(void)d; return ret_f64(asin(u64_f64(a, b))); }
static uint32_t wrap_acos(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { (void)c;(void)d; return ret_f64(acos(u64_f64(a, b))); }
static uint32_t wrap_atan(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { (void)c;(void)d; return ret_f64(atan(u64_f64(a, b))); }
static uint32_t wrap_atan2(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { return ret_f64(atan2(u64_f64(a, b), u64_f64(c, d))); }
static uint32_t wrap_sinh(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { (void)c;(void)d; return ret_f64(sinh(u64_f64(a, b))); }
static uint32_t wrap_cosh(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { (void)c;(void)d; return ret_f64(cosh(u64_f64(a, b))); }
static uint32_t wrap_tanh(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { (void)c;(void)d; return ret_f64(tanh(u64_f64(a, b))); }
static uint32_t wrap_sqrt(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { (void)c;(void)d; return ret_f64(sqrt(u64_f64(a, b))); }
static uint32_t wrap_pow(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { return ret_f64(pow(u64_f64(a, b), u64_f64(c, d))); }
static uint32_t wrap_exp(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { (void)c;(void)d; return ret_f64(exp(u64_f64(a, b))); }
static uint32_t wrap_exp2(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { (void)c;(void)d; return ret_f64(exp2(u64_f64(a, b))); }
static uint32_t wrap_math_log(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { (void)c;(void)d; return ret_f64(log(u64_f64(a, b))); }
static uint32_t wrap_log10(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { (void)c;(void)d; return ret_f64(log10(u64_f64(a, b))); }
static uint32_t wrap_floor(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { (void)c;(void)d; return ret_f64(floor(u64_f64(a, b))); }
static uint32_t wrap_fmod(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { return ret_f64(fmod(u64_f64(a, b), u64_f64(c, d))); }
static uint32_t wrap_ldexp(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { (void)d; return ret_f64(ldexp(u64_f64(a, b), (int)c)); }
static uint32_t wrap_frexp(uint32_t a, uint32_t b, uint32_t ep, uint32_t d) {
    (void)d; int e = 0; double r = frexp(u64_f64(a, b), &e);
    int32_t *p = (int32_t *)host(ep); if (p) *p = e;
    return ret_f64(r);
}
static uint32_t wrap_modf(uint32_t a, uint32_t b, uint32_t ip, uint32_t d) {
    (void)d; double iv = 0.0; double r = modf(u64_f64(a, b), &iv);
    uint8_t *p = host(ip); if (p) memcpy(p, &iv, 8);
    return ret_f64(r);
}
static uint32_t wrap_isinf(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { (void)c;(void)d; return (uint32_t)isinf(u64_f64(a, b)); }

/* zlib 32-bit z_stream marshaling */
typedef struct {
    uint32_t next_in, avail_in, total_in;
    uint32_t next_out, avail_out, total_out;
    uint32_t msg, state, zalloc, zfree, opaque;
    int32_t  data_type;
    uint32_t adler, reserved;
} z_stream32;

static uint32_t wrap_uncompress(uint32_t dst, uint32_t dstlen_va, uint32_t src, uint32_t srclen)
{
    uint32_t *dl = (uint32_t *)host(dstlen_va);
    if (!dl) return (uint32_t)Z_MEM_ERROR;
    uLongf dlen = *dl;
    int rc = uncompress(host(dst), &dlen, host(src), srclen);
    *dl = (uint32_t)dlen;
    return (uint32_t)rc;
}
static uint32_t wrap_crc32(uint32_t crc, uint32_t buf, uint32_t len, uint32_t a)
{ (void)a; return (uint32_t)crc32(crc, buf ? host(buf) : NULL, len); }
static uint32_t wrap_adler32(uint32_t adl, uint32_t buf, uint32_t len, uint32_t a)
{ (void)a; return (uint32_t)adler32(adl, buf ? host(buf) : NULL, len); }
static uint32_t wrap_inflateInit2(uint32_t st_va, uint32_t wbits, uint32_t ver, uint32_t sz)
{
    (void)ver; (void)sz;
    z_stream32 *g = (z_stream32 *)host(st_va); if (!g) return (uint32_t)Z_STREAM_ERROR;
    z_stream *hz = calloc(1, sizeof(*hz)); if (!hz) return (uint32_t)Z_MEM_ERROR;
    int rc = inflateInit2(hz, (int)wbits);
    if (rc != Z_OK) { free(hz); return (uint32_t)rc; }
    g->state = tl_a32_intern_host(hz);
    g->total_in = 0; g->total_out = 0; g->adler = (uint32_t)hz->adler;
    return (uint32_t)rc;
}
static uint32_t wrap_inflateInit(uint32_t st_va, uint32_t ver, uint32_t sz, uint32_t a)
{ (void)a; return wrap_inflateInit2(st_va, MAX_WBITS, ver, sz); }
static uint32_t wrap_inflate(uint32_t st_va, uint32_t flush, uint32_t a, uint32_t b)
{
    (void)a; (void)b;
    z_stream32 *g = (z_stream32 *)host(st_va); if (!g) return (uint32_t)Z_STREAM_ERROR;
    z_stream *hz = (z_stream *)tl_a32_hostptr(g->state); if (!hz) return (uint32_t)Z_STREAM_ERROR;
    uint32_t in_va = g->next_in, out_va = g->next_out;
    uint8_t *in_p = host(in_va), *out_p = host(out_va);
    hz->next_in = in_p; hz->avail_in = g->avail_in;
    hz->next_out = out_p; hz->avail_out = g->avail_out;
    int rc = inflate(hz, (int)flush);
    if (in_p && hz->next_in >= in_p) g->next_in = in_va + (uint32_t)(hz->next_in - in_p);
    if (out_p && hz->next_out >= out_p) g->next_out = out_va + (uint32_t)(hz->next_out - out_p);
    g->avail_in = hz->avail_in; g->total_in = (uint32_t)hz->total_in;
    g->avail_out = hz->avail_out; g->total_out = (uint32_t)hz->total_out;
    g->adler = (uint32_t)hz->adler;
    return (uint32_t)rc;
}
static uint32_t wrap_inflateReset(uint32_t st_va, uint32_t a, uint32_t b, uint32_t c)
{
    (void)a; (void)b; (void)c;
    z_stream32 *g = (z_stream32 *)host(st_va);
    z_stream *hz = g ? (z_stream *)tl_a32_hostptr(g->state) : NULL;
    return hz ? (uint32_t)inflateReset(hz) : (uint32_t)Z_STREAM_ERROR;
}
static uint32_t wrap_inflateEnd(uint32_t st_va, uint32_t a, uint32_t b, uint32_t c)
{
    (void)a; (void)b; (void)c;
    z_stream32 *g = (z_stream32 *)host(st_va);
    z_stream *hz = g ? (z_stream *)tl_a32_hostptr(g->state) : NULL;
    if (!hz) return (uint32_t)Z_OK;
    int rc = inflateEnd(hz);
    g->state = 0;
    return (uint32_t)rc;
}
static uint32_t wrap_deflateInit2(uint32_t st_va, uint32_t lvl, uint32_t meth, uint32_t wbits)
{
    int mem = (int)stk(0), strat = (int)stk(1);
    z_stream32 *g = (z_stream32 *)host(st_va); if (!g) return (uint32_t)Z_STREAM_ERROR;
    z_stream *hz = calloc(1, sizeof(*hz)); if (!hz) return (uint32_t)Z_MEM_ERROR;
    int rc = deflateInit2(hz, (int)lvl, (int)meth, (int)wbits, mem, strat);
    if (rc != Z_OK) { free(hz); return (uint32_t)rc; }
    g->state = tl_a32_intern_host(hz);
    return (uint32_t)rc;
}
static uint32_t wrap_deflateInit(uint32_t st_va, uint32_t lvl, uint32_t ver, uint32_t sz)
{
    (void)ver; (void)sz;
    z_stream32 *g = (z_stream32 *)host(st_va); if (!g) return (uint32_t)Z_STREAM_ERROR;
    z_stream *hz = calloc(1, sizeof(*hz)); if (!hz) return (uint32_t)Z_MEM_ERROR;
    int rc = deflateInit(hz, (int)lvl);
    if (rc != Z_OK) { free(hz); return (uint32_t)rc; }
    g->state = tl_a32_intern_host(hz);
    return (uint32_t)rc;
}
static uint32_t wrap_deflate(uint32_t st_va, uint32_t flush, uint32_t a, uint32_t b)
{
    (void)a; (void)b;
    z_stream32 *g = (z_stream32 *)host(st_va); if (!g) return (uint32_t)Z_STREAM_ERROR;
    z_stream *hz = (z_stream *)tl_a32_hostptr(g->state); if (!hz) return (uint32_t)Z_STREAM_ERROR;
    uint32_t in_va = g->next_in, out_va = g->next_out;
    uint8_t *in_p = host(in_va), *out_p = host(out_va);
    hz->next_in = in_p; hz->avail_in = g->avail_in;
    hz->next_out = out_p; hz->avail_out = g->avail_out;
    int rc = deflate(hz, (int)flush);
    if (in_p && hz->next_in >= in_p) g->next_in = in_va + (uint32_t)(hz->next_in - in_p);
    if (out_p && hz->next_out >= out_p) g->next_out = out_va + (uint32_t)(hz->next_out - out_p);
    g->avail_in = hz->avail_in; g->total_in = (uint32_t)hz->total_in;
    g->avail_out = hz->avail_out; g->total_out = (uint32_t)hz->total_out;
    g->adler = (uint32_t)hz->adler;
    return (uint32_t)rc;
}
static uint32_t wrap_deflateEnd(uint32_t st_va, uint32_t a, uint32_t b, uint32_t c)
{
    (void)a; (void)b; (void)c;
    z_stream32 *g = (z_stream32 *)host(st_va);
    z_stream *hz = g ? (z_stream *)tl_a32_hostptr(g->state) : NULL;
    if (!hz) return (uint32_t)Z_OK;
    int rc = deflateEnd(hz);
    g->state = 0;
    return (uint32_t)rc;
}
static uint32_t wrap_gzopen(uint32_t path, uint32_t mode, uint32_t a, uint32_t b)
{
    (void)a; (void)b;
    const char *p = (const char *)host(path), *m = (const char *)host(mode);
    return (p && m) ? tl_a32_intern_host(gzopen(p, m)) : 0;
}
static uint32_t wrap_gzread(uint32_t f, uint32_t buf, uint32_t len, uint32_t a)
{
    (void)a; gzFile gf = (gzFile)tl_a32_hostptr(f); void *p = host(buf);
    return (gf && p) ? (uint32_t)gzread(gf, p, len) : (uint32_t)-1;
}
static uint32_t wrap_gzclose(uint32_t f, uint32_t a, uint32_t b, uint32_t c)
{
    (void)a; (void)b; (void)c; gzFile gf = (gzFile)tl_a32_hostptr(f);
    return gf ? (uint32_t)gzclose(gf) : 0;
}
static uint32_t wrap_zlibVersion(uint32_t a, uint32_t b, uint32_t c, uint32_t d)
{
    (void)a; (void)b; (void)c; (void)d;
    static uint32_t zv = 0;
    if (!zv) { const char *s = zlibVersion(); zv = halloc((uint32_t)strlen(s) + 1u); if (zv) strcpy((char *)host(zv), s); }
    return zv;
}

/* OpenGL ES 2.0 dispatcher through Husk's ANGLE (tl_egl_resolve) */
static uint32_t wrap_gl(const char *nm, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3)
{
    void *fn = tl_egl_resolve(nm);
    if (!fn) fn = tl_bionic_find(nm);
    if (!fn) return 0;

    /* 0-arg returning uint32 */
    if (!strcmp(nm, "glGetError") || !strcmp(nm, "glCreateProgram"))
        return ((uint32_t (*)(void))fn)();
    /* 1-arg uint32 -> uint32 */
    if (!strcmp(nm, "glCreateShader") || !strcmp(nm, "glIsEnabled") || !strcmp(nm, "glCheckFramebufferStatus"))
        return ((uint32_t (*)(uint32_t))fn)(r0);
    /* 1-arg uint32 -> void */
    if (!strcmp(nm, "glEnable") || !strcmp(nm, "glDisable") || !strcmp(nm, "glDepthFunc") ||
        !strcmp(nm, "glClear") || !strcmp(nm, "glEnableVertexAttribArray") || !strcmp(nm, "glDisableVertexAttribArray") ||
        !strcmp(nm, "glStencilMask") || !strcmp(nm, "glDepthMask") || !strcmp(nm, "glClearStencil") ||
        !strcmp(nm, "glCompileShader") || !strcmp(nm, "glLinkProgram") || !strcmp(nm, "glDeleteShader") ||
        !strcmp(nm, "glDeleteProgram") || !strcmp(nm, "glUseProgram") || !strcmp(nm, "glBlendEquation") ||
        !strcmp(nm, "glActiveTexture") || !strcmp(nm, "glGenerateMipmap")) {
        ((void (*)(uint32_t))fn)(r0); return 0;
    }
    /* 1-arg float -> void */
    if (!strcmp(nm, "glClearDepthf") || !strcmp(nm, "glLineWidth")) {
        ((void (*)(float))fn)(u32_f32(r0)); return 0;
    }
    /* 2-arg uint32 -> void */
    if (!strcmp(nm, "glBindBuffer") || !strcmp(nm, "glBindFramebuffer") || !strcmp(nm, "glBindRenderbuffer") ||
        !strcmp(nm, "glPixelStorei") || !strcmp(nm, "glAttachShader") || !strcmp(nm, "glBlendFunc") ||
        !strcmp(nm, "glBindTexture") || !strcmp(nm, "glUniform1i")) {
        ((void (*)(uint32_t, uint32_t))fn)(r0, r1); return 0;
    }
    /* 3-arg uint32 -> void */
    if (!strcmp(nm, "glDrawArrays") || !strcmp(nm, "glStencilFunc") || !strcmp(nm, "glStencilOp") ||
        !strcmp(nm, "glTexParameteri") || !strcmp(nm, "glUniform2i")) {
        ((void (*)(uint32_t, uint32_t, uint32_t))fn)(r0, r1, r2); return 0;
    }
    /* 4-arg uint32 -> void */
    if (!strcmp(nm, "glViewport") || !strcmp(nm, "glScissor") || !strcmp(nm, "glRenderbufferStorage") ||
        !strcmp(nm, "glFramebufferRenderbuffer") || !strcmp(nm, "glUniform3i")) {
        ((void (*)(uint32_t, uint32_t, uint32_t, uint32_t))fn)(r0, r1, r2, r3); return 0;
    }
    /* 5-arg uint32 -> void */
    if (!strcmp(nm, "glFramebufferTexture2D") || !strcmp(nm, "glUniform4i")) {
        ((void (*)(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t))fn)(r0, r1, r2, r3, stk(0)); return 0;
    }
    /* Float clear / uniform */
    if (!strcmp(nm, "glClearColor")) {
        ((void (*)(float, float, float, float))fn)(u32_f32(r0), u32_f32(r1), u32_f32(r2), u32_f32(r3)); return 0;
    }
    if (!strcmp(nm, "glUniform1f")) { ((void (*)(int32_t, float))fn)((int32_t)r0, u32_f32(r1)); return 0; }
    if (!strcmp(nm, "glUniform2f")) { ((void (*)(int32_t, float, float))fn)((int32_t)r0, u32_f32(r1), u32_f32(r2)); return 0; }
    if (!strcmp(nm, "glUniform3f")) { ((void (*)(int32_t, float, float, float))fn)((int32_t)r0, u32_f32(r1), u32_f32(r2), u32_f32(r3)); return 0; }
    if (!strcmp(nm, "glUniform4f")) { ((void (*)(int32_t, float, float, float, float))fn)((int32_t)r0, u32_f32(r1), u32_f32(r2), u32_f32(r3), u32_f32(stk(0))); return 0; }
    /* Uniform vectors (int32 loc, int32 count, const void *ptr) */
    if (!strcmp(nm, "glUniform1iv") || !strcmp(nm, "glUniform2iv") || !strcmp(nm, "glUniform3iv") || !strcmp(nm, "glUniform4iv") ||
        !strcmp(nm, "glUniform1fv") || !strcmp(nm, "glUniform2fv") || !strcmp(nm, "glUniform3fv") || !strcmp(nm, "glUniform4fv")) {
        ((void (*)(int32_t, int32_t, const void *))fn)((int32_t)r0, (int32_t)r1, host(r2)); return 0;
    }
    if (!strcmp(nm, "glUniformMatrix4fv") || !strcmp(nm, "glUniformMatrix3fv") || !strcmp(nm, "glUniformMatrix2fv")) {
        ((void (*)(int32_t, int32_t, uint8_t, const void *))fn)((int32_t)r0, (int32_t)r1, (uint8_t)r2, host(r3)); return 0;
    }
    /* Gen / Delete / Get (int32, void *) */
    if (!strcmp(nm, "glGenBuffers") || !strcmp(nm, "glDeleteBuffers") ||
        !strcmp(nm, "glGenFramebuffers") || !strcmp(nm, "glDeleteFramebuffers") ||
        !strcmp(nm, "glGenRenderbuffers") || !strcmp(nm, "glDeleteRenderbuffers") ||
        !strcmp(nm, "glGenTextures") || !strcmp(nm, "glDeleteTextures") ||
        !strcmp(nm, "glGetIntegerv") || !strcmp(nm, "glGetFloatv") || !strcmp(nm, "glGetBooleanv")) {
        ((void (*)(uint32_t, void *))fn)(r0, host(r1)); return 0;
    }
    if (!strcmp(nm, "glGetShaderiv") || !strcmp(nm, "glGetProgramiv")) {
        ((void (*)(uint32_t, uint32_t, void *))fn)(r0, r1, host(r2)); return 0;
    }
    if (!strcmp(nm, "glGetShaderInfoLog") || !strcmp(nm, "glGetProgramInfoLog") || !strcmp(nm, "glGetShaderSource")) {
        ((void (*)(uint32_t, int32_t, void *, void *))fn)(r0, (int32_t)r1, host(r2), host(r3)); return 0;
    }
    if (!strcmp(nm, "glGetString")) {
        for (int i = 0; i < G_glstr_n; i++) if (G_glstr_key[i] == r0) return G_glstr_va[i];
        const char *s = ((const char *(*)(uint32_t))fn)(r0);
        if (!s) return 0;
        uint32_t p = halloc((uint32_t)strlen(s) + 1u);
        if (p) memcpy(host(p), s, strlen(s) + 1u);
        if (G_glstr_n < 16) { G_glstr_key[G_glstr_n] = r0; G_glstr_va[G_glstr_n] = p; G_glstr_n++; }
        return p;
    }
    if (!strcmp(nm, "glGetUniformLocation") || !strcmp(nm, "glGetAttribLocation")) {
        return (uint32_t)((int32_t (*)(uint32_t, const char *))fn)(r0, (const char *)host(r1));
    }
    if (!strcmp(nm, "glBindAttribLocation")) {
        ((void (*)(uint32_t, uint32_t, const char *))fn)(r0, r1, (const char *)host(r2)); return 0;
    }
    if (!strcmp(nm, "glShaderSource")) {
        int32_t count = (int32_t)r1;
        if (count <= 0 || count > 64) return 0;
        const char *strs[64];
        uint32_t *gstrs = (uint32_t *)host(r2);
        if (!gstrs) return 0;
        for (int i = 0; i < count; i++) strs[i] = (const char *)host(gstrs[i]);
        ((void (*)(uint32_t, int32_t, const char **, const int32_t *))fn)(r0, count, strs, (const int32_t *)host(r3));
        return 0;
    }
    if (!strcmp(nm, "glBufferData")) {
        ((void (*)(uint32_t, intptr_t, const void *, uint32_t))fn)(r0, (intptr_t)(int32_t)r1, r2 ? host(r2) : NULL, r3);
        return 0;
    }
    if (!strcmp(nm, "glBufferSubData")) {
        ((void (*)(uint32_t, intptr_t, intptr_t, const void *))fn)(r0, (intptr_t)(int32_t)r1, (intptr_t)(int32_t)r2, host(r3));
        return 0;
    }
    if (!strcmp(nm, "glVertexAttribPointer")) {
        uint32_t stride = stk(0), ptr = stk(1);
        int32_t vbo = 0;
        void (*getiv)(uint32_t, int32_t *) = tl_egl_resolve("glGetIntegerv");
        if (getiv) getiv(0x8894u /* GL_ARRAY_BUFFER_BINDING */, &vbo);
        const void *hp = vbo ? (const void *)(uintptr_t)ptr : (ptr ? host(ptr) : NULL);
        ((void (*)(uint32_t, int32_t, uint32_t, uint8_t, int32_t, const void *))fn)(r0, (int32_t)r1, r2, (uint8_t)r3, (int32_t)stride, hp);
        return 0;
    }
    if (!strcmp(nm, "glDrawElements")) {
        int32_t ebo = 0;
        void (*getiv)(uint32_t, int32_t *) = tl_egl_resolve("glGetIntegerv");
        if (getiv) getiv(0x8895u /* GL_ELEMENT_ARRAY_BUFFER_BINDING */, &ebo);
        const void *hp = ebo ? (const void *)(uintptr_t)r3 : (r3 ? host(r3) : NULL);
        ((void (*)(uint32_t, int32_t, uint32_t, const void *))fn)(r0, (int32_t)r1, r2, hp);
        return 0;
    }
    if (!strcmp(nm, "glTexImage2D")) {
        uint32_t h = stk(0), border = stk(1), fmt = stk(2), type = stk(3), px = stk(4);
        ((void (*)(uint32_t, int32_t, int32_t, int32_t, int32_t, int32_t, uint32_t, uint32_t, const void *))fn)(
            r0, (int32_t)r1, (int32_t)r2, (int32_t)r3, (int32_t)h, (int32_t)border, fmt, type, px ? host(px) : NULL);
        return 0;
    }
    if (!strcmp(nm, "glTexSubImage2D")) {
        uint32_t w = stk(0), h = stk(1), fmt = stk(2), type = stk(3), px = stk(4);
        ((void (*)(uint32_t, int32_t, int32_t, int32_t, int32_t, int32_t, uint32_t, uint32_t, const void *))fn)(
            r0, (int32_t)r1, (int32_t)r2, (int32_t)r3, (int32_t)w, (int32_t)h, fmt, type, px ? host(px) : NULL);
        return 0;
    }
    if (!strcmp(nm, "glCompressedTexImage2D")) {
        uint32_t h = stk(0), border = stk(1), img_sz = stk(2), data = stk(3);
        ((void (*)(uint32_t, int32_t, uint32_t, int32_t, int32_t, int32_t, int32_t, const void *))fn)(
            r0, (int32_t)r1, r2, (int32_t)r3, (int32_t)h, (int32_t)border, (int32_t)img_sz, data ? host(data) : NULL);
        return 0;
    }
    if (!strcmp(nm, "glReadPixels")) {
        uint32_t fmt = stk(0), type = stk(1), px = stk(2);
        ((void (*)(int32_t, int32_t, int32_t, int32_t, uint32_t, uint32_t, void *))fn)(
            (int32_t)r0, (int32_t)r1, (int32_t)r2, (int32_t)r3, fmt, type, host(px));
        return 0;
    }
    return 0;
}

static void seed_imports(void)
{
    intern_imp("memcpy", (void *)(uintptr_t)wrap_memcpy, 0);
    intern_imp("memmove", (void *)(uintptr_t)wrap_memmove, 0);
    intern_imp("memset", (void *)(uintptr_t)wrap_memset, 0);
    intern_imp("memcmp", (void *)(uintptr_t)wrap_memcmp, 0);
    intern_imp("strlen", (void *)(uintptr_t)wrap_strlen, 0);
    intern_imp("strcmp", (void *)(uintptr_t)wrap_strcmp, 0);
    intern_imp("strcpy", (void *)(uintptr_t)wrap_strcpy, 0);
    intern_imp("strncpy", (void *)(uintptr_t)wrap_strncpy, 0);
    intern_imp("strncmp", (void *)(uintptr_t)wrap_strncmp, 0);
    intern_imp("malloc", (void *)(uintptr_t)wrap_malloc, 0);
    intern_imp("free", (void *)(uintptr_t)wrap_free, 0);
    intern_imp("calloc", (void *)(uintptr_t)wrap_calloc, 0);
    intern_imp("realloc", (void *)(uintptr_t)wrap_realloc, 0);
    intern_imp("abort", (void *)(uintptr_t)wrap_abort, 0);
    intern_imp("__stack_chk_fail", (void *)(uintptr_t)wrap_abort, 0);
    intern_imp("__android_log_print", (void *)(uintptr_t)wrap_log, 0);
    intern_imp("__android_log_write", (void *)(uintptr_t)wrap_log, 0);
    intern_imp("__aeabi_atexit", (void *)(uintptr_t)wrap_aeabi_atexit, 0);
    intern_imp("__cxa_atexit", (void *)(uintptr_t)wrap_aeabi_atexit, 0);
    intern_imp("__cxa_finalize", (void *)(uintptr_t)wrap_ok, 0);
    intern_imp("pipe", (void *)(uintptr_t)wrap_pipe, 0);
    intern_imp("close", (void *)(uintptr_t)wrap_close, 0);
    intern_imp("read", (void *)(uintptr_t)wrap_read, 0);
    intern_imp("write", (void *)(uintptr_t)wrap_write, 0);
    intern_imp("fcntl", (void *)(uintptr_t)wrap_fcntl, 0);
    intern_imp("pthread_create", (void *)(uintptr_t)wrap_pthread_create, 0);
    intern_imp("pthread_mutex_init", (void *)(uintptr_t)wrap_mutex_init, 0);
    intern_imp("pthread_mutex_lock", (void *)(uintptr_t)wrap_mutex_lock, 0);
    intern_imp("pthread_mutex_unlock", (void *)(uintptr_t)wrap_mutex_unlock, 0);
    intern_imp("pthread_mutex_destroy", (void *)(uintptr_t)wrap_mutex_destroy, 0);
    intern_imp("pthread_cond_init", (void *)(uintptr_t)wrap_cond_init, 0);
    intern_imp("pthread_cond_wait", (void *)(uintptr_t)wrap_cond_wait, 0);
    intern_imp("pthread_cond_signal", (void *)(uintptr_t)wrap_cond_signal, 0);
    intern_imp("pthread_cond_broadcast", (void *)(uintptr_t)wrap_cond_broadcast, 0);
    intern_imp("pthread_cond_destroy", (void *)(uintptr_t)wrap_ok, 0);
    intern_imp("pthread_mutexattr_init", (void *)(uintptr_t)wrap_ok, 0);
    intern_imp("pthread_mutexattr_settype", (void *)(uintptr_t)wrap_ok, 0);
    intern_imp("pthread_mutexattr_destroy", (void *)(uintptr_t)wrap_ok, 0);
    intern_imp("pthread_attr_init", (void *)(uintptr_t)wrap_attr_init, 0);
    intern_imp("pthread_attr_setdetachstate", (void *)(uintptr_t)wrap_attr_set, 0);
    intern_imp("pthread_attr_setstacksize", (void *)(uintptr_t)wrap_attr_set, 0);
    intern_imp("pthread_attr_setschedparam", (void *)(uintptr_t)wrap_attr_set, 0);
    intern_imp("pthread_attr_destroy", (void *)(uintptr_t)wrap_ok, 0);
    intern_imp("pthread_attr_getdetachstate", (void *)(uintptr_t)wrap_ok, 0);
    intern_imp("pthread_self", (void *)(uintptr_t)wrap_self, 0);
    intern_imp("pthread_detach", (void *)(uintptr_t)wrap_ok, 0);
    intern_imp("pthread_join", (void *)(uintptr_t)wrap_ok, 0);
    intern_imp("pthread_once", (void *)(uintptr_t)wrap_pthread_once, 0);
    intern_imp("ALooper_prepare", (void *)(uintptr_t)wrap_looper_prepare, 0);
    intern_imp("ALooper_pollAll", (void *)(uintptr_t)wrap_looper_poll, 0);
    intern_imp("ALooper_addFd", (void *)(uintptr_t)wrap_looper_addfd, 0);
    intern_imp("AAssetManager_open", (void *)(uintptr_t)wrap_asset_open, 0);
    intern_imp("AAsset_read", (void *)(uintptr_t)wrap_asset_read, 0);
    intern_imp("AAsset_close", (void *)(uintptr_t)wrap_asset_close, 0);
    intern_imp("AAsset_getLength", (void *)(uintptr_t)wrap_asset_len, 0);
    intern_imp("AAsset_getLength64", (void *)(uintptr_t)wrap_asset_len, 0);
    intern_imp("__aeabi_uidiv", (void *)(uintptr_t)wrap_uidiv, 0);
    intern_imp("__aeabi_uidivmod", (void *)(uintptr_t)wrap_uidivmod, 0);
    intern_imp("__aeabi_idiv", (void *)(uintptr_t)wrap_idiv, 0);
    intern_imp("__aeabi_idivmod", (void *)(uintptr_t)wrap_idivmod, 0);
    intern_imp("__aeabi_uldivmod", (void *)(uintptr_t)wrap_uldivmod, 0);
    intern_imp("__aeabi_memcpy", (void *)(uintptr_t)wrap_memcpy, 0);
    intern_imp("__aeabi_memcpy4", (void *)(uintptr_t)wrap_memcpy, 0);
    intern_imp("__aeabi_memcpy8", (void *)(uintptr_t)wrap_memcpy, 0);
    intern_imp("__aeabi_memmove", (void *)(uintptr_t)wrap_memmove, 0);
    intern_imp("__aeabi_memmove4", (void *)(uintptr_t)wrap_memmove, 0);
    intern_imp("__aeabi_memmove8", (void *)(uintptr_t)wrap_memmove, 0);
    intern_imp("__aeabi_memset", (void *)(uintptr_t)wrap_aeabi_memset, 0);
    intern_imp("__aeabi_memset4", (void *)(uintptr_t)wrap_aeabi_memset, 0);
    intern_imp("__aeabi_memset8", (void *)(uintptr_t)wrap_aeabi_memset, 0);
    intern_imp("__aeabi_memclr", (void *)(uintptr_t)wrap_memclr, 0);
    intern_imp("__aeabi_memclr4", (void *)(uintptr_t)wrap_memclr, 0);
    intern_imp("__aeabi_memclr8", (void *)(uintptr_t)wrap_memclr, 0);
    /* stdio / formatting */
    intern_imp("fopen", (void *)(uintptr_t)wrap_fopen, 0);
    intern_imp("fdopen", (void *)(uintptr_t)wrap_fdopen, 0);
    intern_imp("fread", (void *)(uintptr_t)wrap_fread, 0);
    intern_imp("fwrite", (void *)(uintptr_t)wrap_fwrite, 0);
    intern_imp("fseek", (void *)(uintptr_t)wrap_fseek, 0);
    intern_imp("fseeko", (void *)(uintptr_t)wrap_fseek, 0);
    intern_imp("ftell", (void *)(uintptr_t)wrap_ftell, 0);
    intern_imp("ftello", (void *)(uintptr_t)wrap_ftell, 0);
    intern_imp("fclose", (void *)(uintptr_t)wrap_fclose, 0);
    intern_imp("fflush", (void *)(uintptr_t)wrap_fflush, 0);
    intern_imp("fgets", (void *)(uintptr_t)wrap_fgets, 0);
    intern_imp("fputc", (void *)(uintptr_t)wrap_fputc, 0);
    intern_imp("putc", (void *)(uintptr_t)wrap_fputc, 0);
    intern_imp("fputs", (void *)(uintptr_t)wrap_fputs, 0);
    intern_imp("getc", (void *)(uintptr_t)wrap_getc, 0);
    intern_imp("ungetc", (void *)(uintptr_t)wrap_ungetc, 0);
    intern_imp("putchar", (void *)(uintptr_t)wrap_putchar, 0);
    intern_imp("snprintf", (void *)(uintptr_t)wrap_snprintf, 0);
    intern_imp("vsnprintf", (void *)(uintptr_t)wrap_vsnprintf, 0);
    intern_imp("sprintf", (void *)(uintptr_t)wrap_sprintf, 0);
    intern_imp("vsprintf", (void *)(uintptr_t)wrap_vsprintf, 0);
    intern_imp("printf", (void *)(uintptr_t)wrap_printf, 0);
    intern_imp("fprintf", (void *)(uintptr_t)wrap_fprintf, 0);
    intern_imp("vfprintf", (void *)(uintptr_t)wrap_vfprintf, 0);
    /* time */
    intern_imp("gettimeofday", (void *)(uintptr_t)wrap_gettimeofday, 0);
    intern_imp("clock_gettime", (void *)(uintptr_t)wrap_clock_gettime, 0);
    intern_imp("time", (void *)(uintptr_t)wrap_time, 0);
    intern_imp("usleep", (void *)(uintptr_t)wrap_usleep, 0);
    intern_imp("sleep", (void *)(uintptr_t)wrap_sleep, 0);
    intern_imp("nanosleep", (void *)(uintptr_t)wrap_nanosleep, 0);
    /* string / stdlib / fs */
    intern_imp("__errno", (void *)(uintptr_t)wrap_errno_fn, 0);
    intern_imp("strchr", (void *)(uintptr_t)wrap_strchr, 0);
    intern_imp("strrchr", (void *)(uintptr_t)wrap_strrchr, 0);
    intern_imp("strstr", (void *)(uintptr_t)wrap_strstr, 0);
    intern_imp("strpbrk", (void *)(uintptr_t)wrap_strpbrk, 0);
    intern_imp("strdup", (void *)(uintptr_t)wrap_strdup, 0);
    intern_imp("strcat", (void *)(uintptr_t)wrap_strcat, 0);
    intern_imp("strncat", (void *)(uintptr_t)wrap_strncat, 0);
    intern_imp("strlcat", (void *)(uintptr_t)wrap_strlcat, 0);
    intern_imp("strcasecmp", (void *)(uintptr_t)wrap_strcasecmp, 0);
    intern_imp("strncasecmp", (void *)(uintptr_t)wrap_strncasecmp, 0);
    intern_imp("memchr", (void *)(uintptr_t)wrap_memchr, 0);
    intern_imp("memrchr", (void *)(uintptr_t)wrap_memrchr, 0);
    intern_imp("atoi", (void *)(uintptr_t)wrap_atoi, 0);
    intern_imp("strtol", (void *)(uintptr_t)wrap_strtol, 0);
    intern_imp("strtoul", (void *)(uintptr_t)wrap_strtoul, 0);
    intern_imp("strtoll", (void *)(uintptr_t)wrap_strtoll, 0);
    intern_imp("strtoull", (void *)(uintptr_t)wrap_strtoull, 0);
    intern_imp("strtod", (void *)(uintptr_t)wrap_strtod, 0);
    intern_imp("tolower", (void *)(uintptr_t)wrap_tolower, 0);
    intern_imp("lrand48", (void *)(uintptr_t)wrap_lrand48, 0);
    intern_imp("srand48", (void *)(uintptr_t)wrap_srand48, 0);
    intern_imp("getenv", (void *)(uintptr_t)wrap_getenv, 0);
    intern_imp("getcwd", (void *)(uintptr_t)wrap_getcwd, 0);
    intern_imp("access", (void *)(uintptr_t)wrap_access, 0);
    intern_imp("mkdir", (void *)(uintptr_t)wrap_mkdir, 0);
    intern_imp("unlink", (void *)(uintptr_t)wrap_unlink, 0);
    intern_imp("remove", (void *)(uintptr_t)wrap_unlink, 0);
    intern_imp("rmdir", (void *)(uintptr_t)wrap_rmdir, 0);
    intern_imp("rename", (void *)(uintptr_t)wrap_rename, 0);
    intern_imp("open", (void *)(uintptr_t)wrap_open, 0);
    intern_imp("lseek", (void *)(uintptr_t)wrap_lseek, 0);
    intern_imp("getpid", (void *)(uintptr_t)wrap_getpid, 0);
    intern_imp("stat", (void *)(uintptr_t)wrap_stat, 0);
    intern_imp("lstat", (void *)(uintptr_t)wrap_lstat, 0);
    intern_imp("fstat", (void *)(uintptr_t)wrap_fstat, 0);
    intern_imp("qsort", (void *)(uintptr_t)wrap_qsort, 0);
    intern_imp("bsearch", (void *)(uintptr_t)wrap_bsearch, 0);
    /* libm softfp */
    intern_imp("sinf", (void *)(uintptr_t)wrap_sinf, 0);
    intern_imp("cosf", (void *)(uintptr_t)wrap_cosf, 0);
    intern_imp("tanf", (void *)(uintptr_t)wrap_tanf, 0);
    intern_imp("asinf", (void *)(uintptr_t)wrap_asinf, 0);
    intern_imp("acosf", (void *)(uintptr_t)wrap_acosf, 0);
    intern_imp("atan2f", (void *)(uintptr_t)wrap_atan2f, 0);
    intern_imp("sqrtf", (void *)(uintptr_t)wrap_sqrtf, 0);
    intern_imp("powf", (void *)(uintptr_t)wrap_powf, 0);
    intern_imp("expf", (void *)(uintptr_t)wrap_expf, 0);
    intern_imp("logf", (void *)(uintptr_t)wrap_logf, 0);
    intern_imp("floorf", (void *)(uintptr_t)wrap_floorf, 0);
    intern_imp("ceilf", (void *)(uintptr_t)wrap_ceilf, 0);
    intern_imp("fmodf", (void *)(uintptr_t)wrap_fmodf, 0);
    intern_imp("fabsf", (void *)(uintptr_t)wrap_fabsf, 0);
    intern_imp("sin", (void *)(uintptr_t)wrap_sin, 0);
    intern_imp("cos", (void *)(uintptr_t)wrap_cos, 0);
    intern_imp("tan", (void *)(uintptr_t)wrap_tan, 0);
    intern_imp("asin", (void *)(uintptr_t)wrap_asin, 0);
    intern_imp("acos", (void *)(uintptr_t)wrap_acos, 0);
    intern_imp("atan", (void *)(uintptr_t)wrap_atan, 0);
    intern_imp("atan2", (void *)(uintptr_t)wrap_atan2, 0);
    intern_imp("sinh", (void *)(uintptr_t)wrap_sinh, 0);
    intern_imp("cosh", (void *)(uintptr_t)wrap_cosh, 0);
    intern_imp("tanh", (void *)(uintptr_t)wrap_tanh, 0);
    intern_imp("sqrt", (void *)(uintptr_t)wrap_sqrt, 0);
    intern_imp("pow", (void *)(uintptr_t)wrap_pow, 0);
    intern_imp("exp", (void *)(uintptr_t)wrap_exp, 0);
    intern_imp("exp2", (void *)(uintptr_t)wrap_exp2, 0);
    intern_imp("log", (void *)(uintptr_t)wrap_math_log, 0);
    intern_imp("log10", (void *)(uintptr_t)wrap_log10, 0);
    intern_imp("floor", (void *)(uintptr_t)wrap_floor, 0);
    intern_imp("fmod", (void *)(uintptr_t)wrap_fmod, 0);
    intern_imp("ldexp", (void *)(uintptr_t)wrap_ldexp, 0);
    intern_imp("frexp", (void *)(uintptr_t)wrap_frexp, 0);
    intern_imp("modf", (void *)(uintptr_t)wrap_modf, 0);
    intern_imp("__isinf", (void *)(uintptr_t)wrap_isinf, 0);
    /* zlib */
    intern_imp("uncompress", (void *)(uintptr_t)wrap_uncompress, 0);
    intern_imp("crc32", (void *)(uintptr_t)wrap_crc32, 0);
    intern_imp("adler32", (void *)(uintptr_t)wrap_adler32, 0);
    intern_imp("inflateInit_", (void *)(uintptr_t)wrap_inflateInit, 0);
    intern_imp("inflateInit2_", (void *)(uintptr_t)wrap_inflateInit2, 0);
    intern_imp("inflate", (void *)(uintptr_t)wrap_inflate, 0);
    intern_imp("inflateReset", (void *)(uintptr_t)wrap_inflateReset, 0);
    intern_imp("inflateEnd", (void *)(uintptr_t)wrap_inflateEnd, 0);
    intern_imp("deflateInit_", (void *)(uintptr_t)wrap_deflateInit, 0);
    intern_imp("deflateInit2_", (void *)(uintptr_t)wrap_deflateInit2, 0);
    intern_imp("deflate", (void *)(uintptr_t)wrap_deflate, 0);
    intern_imp("deflateEnd", (void *)(uintptr_t)wrap_deflateEnd, 0);
    intern_imp("gzopen", (void *)(uintptr_t)wrap_gzopen, 0);
    intern_imp("gzread", (void *)(uintptr_t)wrap_gzread, 0);
    intern_imp("gzclose", (void *)(uintptr_t)wrap_gzclose, 0);
    intern_imp("zlibVersion", (void *)(uintptr_t)wrap_zlibVersion, 0);
}

static void *resolve_imp(const char *name)
{
    init_guest_globals();
    if (!strcmp(name, "_ctype_")) return (void *)(uintptr_t)G_ctype_va;
    if (!strcmp(name, "_tolower_tab_")) return (void *)(uintptr_t)G_tolower_va;
    if (!strcmp(name, "_toupper_tab_")) return (void *)(uintptr_t)G_toupper_va;
    if (!strcmp(name, "__sF")) return (void *)(uintptr_t)G_sf_va;
    if (!strcmp(name, "__stack_chk_guard")) return (void *)(uintptr_t)G_guard_va;
    for (int i = 0; i < Gnimp; i++) if (!strcmp(Gimp_name[i], name)) return (void *)(uintptr_t)imp_va(i);
    void *fn = (void *)(uintptr_t)wrap_ok;
    if (!strncmp(name, "AAsset", 6) && strstr(name, "open")) fn = (void *)(uintptr_t)wrap_asset_open;
    else if (!strcmp(name, "ALooper_pollOnce")) fn = (void *)(uintptr_t)wrap_looper_poll;
    int i = intern_imp(name, fn, 0);
    bool is_gl = (name[0] == 'g' && name[1] == 'l' && name[2] >= 'A' && name[2] <= 'Z');
    if (i >= 0 && !is_gl && strncmp(name, "egl", 3) && strncmp(name, "__aeabi_", 8) && strncmp(name, "pthread_", 8)
        && name[0] != 'A' && strncmp(name, "__cxa_", 6) && strncmp(name, "__gnu_", 6)
        && strncmp(name, "_Unwind", 7))
        tl_log_line("a32: import %s stubbed", name);
    return i >= 0 ? (void *)(uintptr_t)imp_va(i) : NULL;
}

/* ------------------------------------------------------------------ JNI 32-bit */

enum {
    J_GetVersion = 4, J_FindClass = 6, J_ThrowNew = 14, J_ExceptionOccurred = 15,
    J_ExceptionDescribe = 16, J_ExceptionClear = 17, J_ExceptionCheck = 228,
    J_NewGlobalRef = 21, J_DeleteLocalRef = 23, J_IsSameObject = 24,
    J_NewObject = 28, J_GetObjectClass = 31, J_GetMethodID = 33,
    J_CallObjectMethod = 34, J_CallBooleanMethod = 37, J_CallIntMethod = 49, J_CallVoidMethod = 61,
    J_GetFieldID = 94, J_GetObjectField = 95, J_GetIntField = 100, J_SetObjectField = 104,
    J_GetStaticMethodID = 113, J_CallStaticObjectMethod = 114, J_CallStaticIntMethod = 129,
    J_CallStaticVoidMethod = 141, J_GetStaticFieldID = 144, J_GetStaticObjectField = 145,
    J_SetStaticObjectField = 154, J_GetStringUTFChars = 169,
    J_ReleaseStringUTFChars = 170, J_GetArrayLength = 171, J_RegisterNatives = 215,
    J_GetJavaVM = 219, J_NewStringUTF = 167
};

static tl_jmeth *Gmids[1024];
static tl_jfield *Gfids[1024];
static int nGmids = 1, nGfids = 1;
static uint32_t to_mid(tl_jmeth *m)
{
    if (!m) return 0;
    for (int i = 1; i < nGmids; i++) if (Gmids[i] == m) return (uint32_t)i;
    if (nGmids >= 1024) return 0;
    int i = nGmids++; Gmids[i] = m; return (uint32_t)i;
}
static tl_jmeth *from_mid(uint32_t h) { return h && h < 1024 ? Gmids[h] : NULL; }
static uint32_t to_fid(tl_jfield *f)
{
    if (!f) return 0;
    for (int i = 1; i < nGfids; i++) if (Gfids[i] == f) return (uint32_t)i;
    if (nGfids >= 1024) return 0;
    int i = nGfids++; Gfids[i] = f; return (uint32_t)i;
}
static tl_jfield *from_fid(uint32_t h) { return h && h < 1024 ? Gfids[h] : NULL; }

static uint32_t pack_ret(tl_jmeth *m, jvalue r)
{
    if (!m) return 0;
    if (m->retk == 'L' || m->retk == '[') return to_h(r.l);
    if (m->retk == 'J' || m->retk == 'D') { CPU.r[1] = (uint32_t)(r.j >> 32); return (uint32_t)r.j; }
    if (m->retk == 'Z') return r.z;
    if (m->retk == 'V') return 0;
    return (uint32_t)r.i;
}
static uint32_t jni_invoke(int kind, uint32_t *a)
{
    /* kind 0 instance, 2 static. a[1]=obj/class, a[2]=mid, a[3...] args */
    tl_jmeth *m = from_mid(a[2]);
    if (!m) return 0;
    jobj *self = kind == 2 ? NULL : from_h(a[1]);
    jvalue args[16]; memset(args, 0, sizeof(args));
    int ng = 3;
    for (int i = 0; i < m->nargs && i < 16; i++) {
        char k = m->argk[i];
        if (k == 'J' || k == 'D') {
            args[i].j = ((uint64_t)a[ng + 1] << 32) | a[ng]; ng += 2;
        } else if (k == 'L' || k == '[') args[i].l = from_h(a[ng++]);
        else args[i].i = (int32_t)a[ng++];
    }
    return pack_ret(m, tl_jni_invoke(self, m, false, args));
}

static uint32_t jcall(int id, uint32_t *a)
{
    (void)tl_jni_env();
    switch (id) {
    case J_GetVersion: return 0x00010006;
    case J_FindClass: {
        const char *n = (const char *)host(a[1]);
        jobj *c = n ? tl_jni_class_object(n) : NULL;
        if (!c) tl_log_line("a32: FindClass %s failed", n ? n : "?");
        return to_h(c);
    }
    case J_ExceptionCheck: return tl_jni_pending() ? 1 : 0;
    case J_ExceptionClear: tl_jni_clear(); return 0;
    case J_ExceptionOccurred: return to_h(tl_jni_pending_object());
    case J_NewGlobalRef: return a[1];
    case J_DeleteLocalRef: return 0;
    case J_IsSameObject: return a[1] == a[2];
    case J_GetObjectClass: {
        jobj *o = from_h(a[1]);
        return o && o->cls && o->cls->mirror ? to_h(o->cls->mirror) : 0;
    }
    case J_GetMethodID:
    case J_GetStaticMethodID: {
        jobj *c = from_h(a[1]);
        const char *nm = (const char *)host(a[2]), *sg = (const char *)host(a[3]);
        if (!c || c->kind != TL_K_CLASS || !nm || !sg) return 0;
        tl_jmeth *m = tl_jni_method(c->klass.jc, nm, sg, id == J_GetStaticMethodID);
        return to_mid(m);
    }
    case J_GetFieldID:
    case J_GetStaticFieldID: {
        jobj *c = from_h(a[1]);
        const char *nm = (const char *)host(a[2]), *sg = (const char *)host(a[3]);
        if (!c || c->kind != TL_K_CLASS || !nm) return 0;
        tl_jfield *f = tl_jni_field(c->klass.jc, nm, sg ? sg : "", id == J_GetStaticFieldID);
        return to_fid(f);
    }
    case J_CallObjectMethod:
    case J_CallBooleanMethod:
    case J_CallIntMethod:
    case J_CallVoidMethod:
        return jni_invoke(0, a);
    case J_CallStaticObjectMethod:
    case J_CallStaticIntMethod:
    case J_CallStaticVoidMethod:
        return jni_invoke(2, a);
    case J_NewObject: {
        jobj *c = from_h(a[1]);
        if (!c || c->kind != TL_K_CLASS) return 0;
        jobj *o = tl_jni_new_object(c->klass.jc);
        uint32_t saved = a[1];
        a[1] = to_h(o);
        jni_invoke(0, a);
        a[1] = saved;
        return to_h(o);
    }
    case J_ThrowNew: {
        jobj *c = from_h(a[1]);
        const char *msg = (const char *)host(a[2]);
        tl_jni_throw(c && c->kind == TL_K_CLASS ? c->klass.jc->name : "java/lang/Error", msg ? msg : "");
        return 0;
    }
    case J_ExceptionDescribe:
        tl_log_line("a32: JNI exception pending");
        return 0;
    case J_GetObjectField:
    case J_GetIntField: {
        jobj *o = from_h(a[1]); tl_jfield *f = from_fid(a[2]);
        jvalue *s = o && f ? tl_jni_field_slot(o, f) : NULL;
        if (!s) return 0;
        return (id == J_GetObjectField) ? to_h(s->l) : (uint32_t)s->i;
    }
    case J_SetObjectField: {
        jobj *o = from_h(a[1]); tl_jfield *f = from_fid(a[2]);
        jvalue *s = o && f ? tl_jni_field_slot(o, f) : NULL;
        if (s) s->l = from_h(a[3]);
        return 0;
    }
    case J_GetStaticObjectField: {
        tl_jfield *f = from_fid(a[2]);
        jobj *c = from_h(a[1]);
        jvalue *s = c && f ? tl_jni_field_slot(c, f) : NULL;
        return s ? to_h(s->l) : 0;
    }
    case J_SetStaticObjectField: {
        tl_jfield *f = from_fid(a[2]);
        jobj *c = from_h(a[1]);
        jvalue *s = c && f ? tl_jni_field_slot(c, f) : NULL;
        if (s) s->l = from_h(a[3]);
        return 0;
    }
    case J_NewStringUTF: {
        const char *s = (const char *)host(a[1]);
        return to_h(tl_jni_new_string(s ? s : ""));
    }
    case J_GetStringUTFChars: {
        jobj *s = from_h(a[1]);
        const char *u = tl_jni_string(s);
        if (!u) return 0;
        uint32_t p = halloc((uint32_t)strlen(u) + 1);
        if (p) memcpy(host(p), u, strlen(u) + 1);
        return p;
    }
    case J_ReleaseStringUTFChars: return 0;
    case J_GetArrayLength: {
        jobj *o = from_h(a[1]);
        return o && (o->kind == TL_K_PRIM_ARRAY || o->kind == TL_K_OBJ_ARRAY) ? o->arr.len : 0;
    }
    case J_GetJavaVM: {
        uint32_t *out = (uint32_t *)host(a[1]);
        if (out) *out = JNI_VM;
        return 0;
    }
    case J_RegisterNatives: {
        jobj *c = from_h(a[1]);
        uint32_t tbl = a[2]; int n = (int)a[3];
        if (!c || c->kind != TL_K_CLASS) return -1;
        for (int i = 0; i < n; i++) {
            uint32_t *e = (uint32_t *)host(tbl + (uint32_t)i * 12);
            if (!e) continue;
            const char *nm_ = (const char *)host(e[0]);
            const char *sg = (const char *)host(e[1]);
            tl_jni_register_one(c, nm_, sg, tl_a32_sym_tag(e[2]));
        }
        return 0;
    }
    default:
        tl_log_line("a32: JNI #%d not translated yet", id);
        return 0;
    }
}

/* ------------------------------------------------------------------ ELF32 */

typedef struct {
    uint8_t e[16]; uint16_t type, mach; uint32_t ver, entry, phoff, shoff, flags;
    uint16_t ehsize, phentsize, phnum, shentsize, shnum, shstrndx;
} ehdr32;
typedef struct { uint32_t type, off, vaddr, paddr, filesz, memsz, flags, align; } phdr32;
typedef struct { uint32_t tag, val; } dyn32;
typedef struct { uint32_t name, value, size; uint8_t info, other; uint16_t shndx; } sym32;
typedef struct { uint32_t off, info; } rel32;

static struct a32_mapped {
    tl_lib *L;
    uint32_t strtab, symtab, syment, slide, init, init_array, init_arraysz, nsyms;
} M[64];

static uint32_t lookup_export(const char *nm)
{
    if (!nm || !nm[0]) return 0;
    for (int i = 0; i < nM; i++) {
        uint32_t strtab = M[i].strtab, symtab = M[i].symtab, ent = M[i].syment, slide = M[i].slide;
        uint32_t n = M[i].nsyms ? M[i].nsyms : 65536u;
        for (uint32_t s = 1; s < n; s++) {
            uint8_t *p = host(symtab + s * ent);
            if (!p) break;
            sym32 sy; memcpy(&sy, p, sizeof(sy));
            const char *n2 = sy.name ? (const char *)host(strtab + sy.name) : NULL;
            if (n2 && !strcmp(n2, nm) && sy.shndx) return sy.value + slide;
        }
    }
    return 0;
}

static struct a32_mapped *meta(tl_lib *L)
{
    for (int i = 0; i < nM; i++) if (M[i].L == L) return &M[i];
    return NULL;
}

static uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static uint16_t rd16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }

static uint32_t gwrite(uint32_t va, const void *src, uint32_t n)
{
    uint8_t *d = host(va); if (!d) return 0; memcpy(d, src, n); return n;
}

bool tl_a32_map(tl_lib *L, const char *name, uint8_t *file, size_t flen)
{
    if (!tl_a32_is_elf(file, flen)) return false;
    if (!Gmem) {
        Gmem = calloc(1, GSIZE);
        if (!Gmem) return false;
        Gcap = GSIZE; Gheap = GHEAP;
        seed_imports();
        /* JNIEnv / JavaVM: pointer to vtable of import-like JNI slots */
        uint32_t env_ptr = JNI_ENV, vt = JNI_ENV + 16;
        uint32_t vm_ptr = JNI_VM, vvt = JNI_VM + 16;
        gwrite(env_ptr, &vt, 4);
        gwrite(vm_ptr, &vvt, 4);
        init_guest_globals();
        for (int i = 0; i < 256; i++) {
            uint32_t slot = JNI_IMP_BASE + (uint32_t)i * IMP_SLOT;
            uint32_t *e = (uint32_t *)host(vt + (uint32_t)i * 4);
            if (e) *e = slot;
        }
        uint32_t vmfn = JNI_VM_GETENV;
        uint32_t *ve = (uint32_t *)host(vvt + 4 * 6); /* GetEnv is index 6 on JavaVM */
        if (ve) *ve = vmfn;
    }
    ehdr32 eh; memcpy(&eh, file, sizeof(eh));
    if (eh.phoff + (uint32_t)eh.phnum * eh.phentsize > flen) return false;

    uint32_t lo = ~0u, hi = 0;
    for (int i = 0; i < eh.phnum; i++) {
        phdr32 p; memcpy(&p, file + eh.phoff + (size_t)i * eh.phentsize, sizeof(p));
        if (p.type != 1 || !p.memsz) continue;
        if (p.vaddr < lo) lo = p.vaddr;
        if (p.vaddr + p.memsz > hi) hi = p.vaddr + p.memsz;
    }
    if (lo == ~0u) return false;
    uint32_t need = (hi - (lo & ~0xFFFu)) + 0x1000;
    uint32_t base = halloc(need);
    if (!base) { tl_log_line("a32: no guest space for %s", name); return false; }
    uint32_t slide = base - (lo & ~0xFFFu);

    uint32_t dyn_v = 0, dyn_sz = 0;
    for (int i = 0; i < eh.phnum; i++) {
        phdr32 p; memcpy(&p, file + eh.phoff + (size_t)i * eh.phentsize, sizeof(p));
        if (p.type == 1 && p.filesz) {
            uint32_t va = p.vaddr + slide;
            if (p.off + p.filesz <= flen) gwrite(va, file + p.off, p.filesz);
        } else if (p.type == 2) { dyn_v = p.vaddr + slide; dyn_sz = p.filesz; }
    }

    uint32_t strtab = 0, symtab = 0, syment = 16, rel = 0, relsz = 0, pltrel = 0, jmprel = 0, pltrelsz = 0;
    uint32_t init = 0, init_array = 0, init_arraysz = 0, soname = 0, nsyms = 0;
    uint32_t needed[32]; int nneeded = 0;
    if (dyn_v && dyn_sz) {
        for (uint32_t o = 0; o + 8 <= dyn_sz; o += 8) {
            dyn32 d; memcpy(&d, host(dyn_v + o), 8);
            if (d.tag == 0) break;
            else if (d.tag == 5) strtab = d.val + slide;
            else if (d.tag == 6) symtab = d.val + slide;
            else if (d.tag == 11) syment = d.val;
            else if (d.tag == 17) rel = d.val + slide;
            else if (d.tag == 18) relsz = d.val;
            else if (d.tag == 20) pltrel = d.val;
            else if (d.tag == 23) jmprel = d.val + slide;
            else if (d.tag == 2) pltrelsz = d.val;
            else if (d.tag == 12) init = d.val + slide;
            else if (d.tag == 25) init_array = d.val + slide;
            else if (d.tag == 27) init_arraysz = d.val;
            else if (d.tag == 14) soname = d.val;
            else if (d.tag == 4) {
                uint32_t *h = (uint32_t *)host(d.val + slide);
                if (h) nsyms = h[1];
            }
            else if (d.tag == 1 && nneeded < 32) needed[nneeded++] = d.val;
        }
    }

    /* relocations */
    uint32_t rels[2] = { rel, jmprel }; uint32_t rsz[2] = { relsz, pltrelsz };
    for (int t = 0; t < 2; t++) {
        for (uint32_t o = 0; o + 8 <= rsz[t]; o += 8) {
            rel32 r; memcpy(&r, host(rels[t] + o), 8);
            uint32_t *loc = (uint32_t *)host(r.off + slide);
            if (!loc) continue;
            int type = (int)(r.info & 0xff), symi = (int)(r.info >> 8);
            uint32_t S = 0;
            const char *nm = NULL;
            if (symi && symtab && strtab) {
                sym32 s; memcpy(&s, host(symtab + (uint32_t)symi * syment), sizeof(s));
                nm = (const char *)host(strtab + s.name);
                if (s.shndx) S = s.value + slide;
                else if (nm && nm[0]) {
                    uint32_t ex = lookup_export(nm);
                    if (ex) S = ex;
                    else {
                        void *im = resolve_imp(nm);
                        S = (uint32_t)(uintptr_t)im;
                    }
                }
            }
            switch (type) {
            case 2:  *loc += S; break;                  /* ABS32 */
            case 3:  *loc += S - (r.off + slide); break; /* REL32 */
            case 21: *loc = S; break;                   /* GLOB_DAT */
            case 22: *loc = S; break;                   /* JUMP_SLOT */
            case 23: *loc += slide; break;              /* RELATIVE */
            default: break;
            }
            (void)pltrel;
        }
    }

    if (nM >= 64) return false;
    M[nM] = (struct a32_mapped){
        .L = L, .strtab = strtab, .symtab = symtab, .syment = syment ? syment : 16,
        .slide = slide, .init = init, .init_array = init_array, .init_arraysz = init_arraysz, .nsyms = nsyms,
    };
    nM++;
    Gused = true;
    tl_log_line("a32: mapped %s at guest %#x (%u KiB), %d imports", name, base, need / 1024, Gnimp);
    (void)nneeded; (void)needed; (void)soname;
    return true;
}

void *tl_a32_sym(tl_lib *L, const char *name)
{
    struct a32_mapped *m = meta(L);
    if (!m || !name) return NULL;
    uint32_t strtab = m->strtab, symtab = m->symtab;
    uint32_t ent = m->syment;
    uint32_t slide = m->slide;
    if (!symtab || !strtab) return NULL;
    uint32_t n = m->nsyms ? m->nsyms : 65536u;
    for (uint32_t i = 1; i < n; i++) {
        uint8_t *p = host(symtab + i * ent);
        if (!p) break;
        sym32 s; memcpy(&s, p, sizeof(s));
        const char *nm = s.name ? (const char *)host(strtab + s.name) : NULL;
        if (nm && !strcmp(nm, name) && s.shndx)
            return tl_a32_sym_tag(s.value + slide);
    }
    return NULL;
}

/* ------------------------------------------------------------------ CPU */

static bool cond_ok(uint32_t cond)
{
    uint32_t n = (CPU.cpsr >> 31) & 1, z = (CPU.cpsr >> 30) & 1, c = (CPU.cpsr >> 29) & 1, v = (CPU.cpsr >> 28) & 1;
    switch (cond) {
    case 0: return z; case 1: return !z; case 2: return c; case 3: return !c;
    case 4: return n; case 5: return !n; case 6: return v; case 7: return !v;
    case 8: return c && !z; case 9: return !c || z;
    case 10: return n == v; case 11: return n != v;
    case 12: return !z && n == v; case 13: return z || n != v;
    case 14: return true; default: return false;
    }
}

static uint32_t ror32(uint32_t x, unsigned n) { n &= 31; return n ? (x >> n) | (x << (32 - n)) : x; }

static uint32_t shift_reg(uint32_t val, int type, unsigned amt, int *carry)
{
    switch (type & 3) {
    case 0: /* LSL */
        if (amt == 0) return val;
        if (amt < 32) { if (carry) *carry = (val >> (32 - amt)) & 1; return val << amt; }
        if (carry) *carry = amt == 32 ? (val & 1) : 0; return 0;
    case 1: /* LSR */
        if (amt == 0) amt = 32;
        if (amt < 32) { if (carry) *carry = (val >> (amt - 1)) & 1; return val >> amt; }
        if (carry) *carry = amt == 32 ? (int)(val >> 31) : 0; return 0;
    case 2: /* ASR */
        if (amt == 0) amt = 32;
        if (amt >= 32) { if (carry) *carry = (int)(val >> 31); return (int32_t)val < 0 ? 0xFFFFFFFFu : 0; }
        if (carry) *carry = (val >> (amt - 1)) & 1; return (uint32_t)((int32_t)val >> amt);
    default:
        if (amt == 0) { if (carry) *carry = val & 1; return ((CPU.cpsr >> 29) & 1) << 31 | (val >> 1); }
        if (carry) *carry = (val >> (amt - 1)) & 1; return ror32(val, amt);
    }
}

static void set_nz(uint32_t x)
{
    CPU.cpsr = (CPU.cpsr & 0x3FFFFFFFu) | (x & 0x80000000u) | (x == 0 ? 0x40000000u : 0);
}
static void set_nzcv_add(uint32_t a, uint32_t b, uint32_t r)
{
    uint32_t c = ((uint64_t)a + b) >> 32, v = (~(a ^ b) & (a ^ r)) >> 31;
    CPU.cpsr = (CPU.cpsr & 0x0FFFFFFFu) | (r & 0x80000000u) | (r == 0 ? 0x40000000u : 0) | (c << 29) | (v << 28);
}
static void set_nzcv_sub(uint32_t a, uint32_t b, uint32_t r)
{
    uint32_t c = a >= b, v = ((a ^ b) & (a ^ r)) >> 31;
    CPU.cpsr = (CPU.cpsr & 0x0FFFFFFFu) | (r & 0x80000000u) | (r == 0 ? 0x40000000u : 0) | (c << 29) | (v << 28);
}

static uint32_t load32(uint32_t a) { uint32_t v = 0; uint8_t *p = host(a); if (p) memcpy(&v, p, 4); return v; }
static uint32_t load16(uint32_t a) { uint16_t v = 0; uint8_t *p = host(a); if (p) memcpy(&v, p, 2); return v; }
static uint32_t load8(uint32_t a) { uint8_t *p = host(a); return p ? *p : 0; }
static void store32(uint32_t a, uint32_t v) { uint8_t *p = host(a); if (p) memcpy(p, &v, 4); }
static void store16(uint32_t a, uint32_t v) { uint8_t *p = host(a); uint16_t x = (uint16_t)v; if (p) memcpy(p, &x, 2); }
static void store8(uint32_t a, uint32_t v) { uint8_t *p = host(a); if (p) *p = (uint8_t)v; }

static uint32_t pc_val(void)
{
    /* After the decoder has already advanced PC to the next instruction. */
    return CPU.r[R_PC] + ((CPU.cpsr & 0x20) ? 2 : 4);
}

static inline void return_to_lr(void)
{
    uint32_t lr = CPU.r[R_LR];
    if (lr == SENTINEL || lr == 0) {
        CPU.r[R_PC] = lr;
        return;
    }
    CPU.cpsr = (CPU.cpsr & ~0x20u) | ((lr & 1u) << 5);
    CPU.r[R_PC] = lr & ~1u;
}

static void do_jni_import(uint32_t pc)
{
    if (pc == JNI_VM_GETENV) {
        uint32_t *out = (uint32_t *)host(CPU.r[1]);
        if (out) *out = JNI_ENV;
        CPU.r[0] = 0;
        return_to_lr();
        return;
    }
    int jid = (int)((pc - JNI_IMP_BASE) / IMP_SLOT);
    uint32_t args[8] = { CPU.r[0], CPU.r[1], CPU.r[2], CPU.r[3],
                         load32(CPU.r[R_SP]), load32(CPU.r[R_SP]+4),
                         load32(CPU.r[R_SP]+8), load32(CPU.r[R_SP]+12) };
    CPU.r[0] = jcall(jid, args);
    return_to_lr();
}

static void do_import(int idx)
{
    if (idx < 0 || idx >= Gnimp) { return_to_lr(); return; }
    const char *nm = Gimp_name[idx];
    uint32_t r0 = CPU.r[0], r1 = CPU.r[1], r2 = CPU.r[2], r3 = CPU.r[3];
    typedef uint32_t (*f3)(uint32_t, uint32_t, uint32_t);
    typedef uint32_t (*f1)(uint32_t);
    typedef uint32_t (*imp4)(uint32_t, uint32_t, uint32_t, uint32_t);
    typedef void (*f0)(void);
    if (!strncmp(nm, "egl", 3)) CPU.r[0] = wrap_egl(nm, r0, r1, r2, r3);
    else if (nm[0] == 'g' && nm[1] == 'l' && nm[2] >= 'A' && nm[2] <= 'Z')
        CPU.r[0] = wrap_gl(nm, r0, r1, r2, r3);
    else if (!strcmp(nm, "memcpy") || !strcmp(nm, "memmove") || !strcmp(nm, "memset")
             || !strncmp(nm, "__aeabi_memcpy", 14) || !strncmp(nm, "__aeabi_memmove", 15))
        CPU.r[0] = ((f3)Gimp_fn[idx])(r0, r1, r2);
    else if (!strcmp(nm, "strlen")) CPU.r[0] = ((f1)Gimp_fn[idx])(r0);
    else if (!strcmp(nm, "strcmp") || !strcmp(nm, "memcmp"))
        CPU.r[0] = (uint32_t)((int (*)(uint32_t, uint32_t, uint32_t))Gimp_fn[idx])(r0, r1, r2);
    else if (!strcmp(nm, "malloc")) CPU.r[0] = ((f1)Gimp_fn[idx])(r0);
    else if (!strcmp(nm, "free")) ((f1)Gimp_fn[idx])(r0);
    else if (!strcmp(nm, "calloc")) CPU.r[0] = ((f3)Gimp_fn[idx])(r0, r1, 0);
    else if (!strcmp(nm, "abort") || !strcmp(nm, "__stack_chk_fail")) { ((f0)Gimp_fn[idx])(); return; }
    else if (!strncmp(nm, "__android_log", 13)) CPU.r[0] = (uint32_t)wrap_log((int)r0, r1, r2);
    else {
        void *h = Gimp_fn[idx];
        if (h && h != wrap_abort) CPU.r[0] = ((imp4)h)(r0, r1, r2, r3);
        else tl_log_line("a32: import %s unhooked", nm);
    }
    return_to_lr();
}

static int exec_arm(uint32_t insn);
static int exec_thumb(void);

/* 32-bit Thumb first half: 11101…, 11110…, or 1111100x / 1111101x (F800–FBFF).
 * 0xFCxx–0xFFxx is the second half of BL, not a new 32-bit insn. */
static int thumb_is_32(uint16_t h)
{
    if ((h & 0xF800) == 0xE800 || (h & 0xF800) == 0xF000) return 1;
    if ((h & 0xFC00) == 0xF800) return 1;
    return 0;
}
static int thumb_width(uint32_t pc)
{
    return thumb_is_32((uint16_t)load16(pc)) ? 4 : 2;
}

static int it_advance_and_skip(uint32_t pc)
{
    if (!ITn) return 0;
    int skip = !cond_ok(ITcond);
    ITn--;
    if (ITn) {
        ITcond = (uint8_t)((ITcond & 0xE) | ((ITmask >> 4) & 1));
        ITmask = (uint8_t)(ITmask << 1);
    }
    if (!skip) return 0;
    CPU.r[R_PC] = pc + (uint32_t)thumb_width(pc);
    return 1;
}

static int exec_one(void)
{
    uint32_t pc = CPU.r[R_PC];
    if (pc == SENTINEL || pc == 0) return 0;
    if ((pc & 0xFFFFF000u) == 0xFFFF0000u) {
        /* Linux ARMv5 kernel user helpers (kuser) */
        if (pc == 0xFFFF0FC0u) { /* __kuser_cmpxchg(old=r0, new=r1, ptr=r2) */
            uint32_t cur = load32(CPU.r[2]);
            if (cur == CPU.r[0]) {
                store32(CPU.r[2], CPU.r[1]);
                CPU.r[0] = 0;
                CPU.cpsr |= (1u << 29);
            } else {
                CPU.r[0] = 1;
                CPU.cpsr &= ~(1u << 29);
            }
        } else if (pc == 0xFFFF0F60u) { /* __kuser_cmpxchg64(oldp=r0, newp=r1, ptr=r2) */
            uint8_t *o = host(CPU.r[0]), *nw = host(CPU.r[1]), *ptr = host(CPU.r[2]);
            if (o && nw && ptr && memcmp(ptr, o, 8) == 0) {
                memcpy(ptr, nw, 8);
                CPU.r[0] = 0;
                CPU.cpsr |= (1u << 29);
            } else {
                CPU.r[0] = 1;
                CPU.cpsr &= ~(1u << 29);
            }
        } else if (pc == 0xFFFF0FA0u) { /* __kuser_memory_barrier */
            __sync_synchronize();
        } else if (pc == 0xFFFF0FE0u) { /* __kuser_get_tls */
            static uint32_t kuser_tls = 0;
            if (!kuser_tls) kuser_tls = halloc(256);
            CPU.r[0] = kuser_tls;
        }
        return_to_lr();
        return 1;
    }
    if (pc >= IMP_BASE && pc < JNI_IMP_BASE) {
        int idx = (int)((pc - IMP_BASE) / IMP_SLOT);
        do_import(idx);
        return 1;
    }
    if (pc >= JNI_IMP_BASE && pc < JNI_ENV) {
        do_jni_import(pc);
        return 1;
    }
    if (CPU.cpsr & 0x20) {
        if (it_advance_and_skip(pc)) { Gunk = 0; return 1; }
        int before = Gunk;
        int r = exec_thumb();
        if (r && Gunk == before) Gunk = 0;
        return r;
    }
    uint32_t insn = load32(pc);
    CPU.r[R_PC] = pc + 4;
    int before = Gunk;
    int r = exec_arm(insn);
    if (r && Gunk == before) Gunk = 0;
    return r;
}

static int exec_arm(uint32_t insn)
{
    unsigned cond = insn >> 28;
    if (cond != 0xE && cond != 0xF && !cond_ok(cond)) return 1;
    /* branch */
    if ((insn & 0x0E000000u) == 0x0A000000u && cond != 0xF) {
        int32_t off = ((int32_t)(insn << 8) >> 6);
        if (insn & (1u << 24)) CPU.r[R_LR] = CPU.r[R_PC];
        CPU.r[R_PC] = (pc_val() + (uint32_t)off) & ~1u;
        return 1;
    }
    /* bx / blx reg */
    if ((insn & 0x0FFFFFD0u) == 0x012FFF10u) {
        uint32_t t = CPU.r[insn & 15];
        if ((insn & 0xF0) == 0x30) CPU.r[R_LR] = CPU.r[R_PC]; /* blx */
        CPU.cpsr = (CPU.cpsr & ~0x20u) | ((t & 1) << 5);
        CPU.r[R_PC] = t & ~1u;
        return 1;
    }
    /* blx imm */
    if ((insn & 0xFE000000u) == 0xFA000000u) {
        int32_t off = ((int32_t)(insn << 8) >> 6) | ((insn >> 23) & 2);
        CPU.r[R_LR] = CPU.r[R_PC];
        CPU.cpsr |= 0x20;
        CPU.r[R_PC] = (pc_val() + (uint32_t)off) & ~1u;
        return 1;
    }
    /* svc: Linux syscalls are not implemented; counting them as success reset the
     * stuck-insn abort and left constructors spinning for minutes. */
    if ((insn & 0x0F000000u) == 0x0F000000u) {
        if (++Gunk < 8) tl_log_line("a32: svc #%u", insn & 0xFFFFFFu);
        if (Gunk > 32) { CPU.r[R_PC] = SENTINEL; return 0; }
        return 1;
    }
    /* ldr/str */
    if ((insn & 0x0C000000u) == 0x04000000u) {
        int rn = (insn >> 16) & 15, rd = (insn >> 12) & 15;
        int p = (insn >> 24) & 1, u = (insn >> 23) & 1, b = (insn >> 22) & 1, w = (insn >> 21) & 1, l = (insn >> 20) & 1;
        uint32_t off, base = (rn == 15) ? pc_val() : CPU.r[rn];
        if (insn & (1u << 25)) {
            unsigned sh = (insn >> 5) & 3, amt = (insn >> 7) & 31;
            off = shift_reg(CPU.r[insn & 15], (int)sh, amt, NULL);
        } else off = insn & 0xFFF;
        uint32_t addr = p ? (u ? base + off : base - off) : base;
        if (l) {
            uint32_t v = b ? load8(addr) : load32(addr);
            if (rd == 15) { CPU.cpsr = (CPU.cpsr & ~0x20u) | ((v & 1) << 5); CPU.r[R_PC] = v & ~1u; }
            else CPU.r[rd] = v;
        } else {
            uint32_t v = (rd == 15) ? pc_val() : CPU.r[rd];
            if (b) store8(addr, v); else store32(addr, v);
        }
        if (!p) addr = u ? base + off : base - off;
        if ((!p || w) && rn != 15) CPU.r[rn] = addr;
        return 1;
    }
    /* extra ld/st half */
    if ((insn & 0x0E000090u) == 0x00000090u && ((insn >> 5) & 3)) {
        int rn = (insn >> 16) & 15, rd = (insn >> 12) & 15;
        int p = (insn >> 24) & 1, u = (insn >> 23) & 1, w = (insn >> 21) & 1, l = (insn >> 20) & 1;
        int op = (insn >> 5) & 3;
        uint32_t off = (insn & (1u << 22)) ? ((insn >> 4) & 0xF0) | (insn & 0xF) : CPU.r[insn & 15];
        uint32_t base = (rn == 15) ? pc_val() : CPU.r[rn];
        uint32_t addr = p ? (u ? base + off : base - off) : base;
        if (l) {
            if (op == 1) CPU.r[rd] = load16(addr);
            else if (op == 2) CPU.r[rd] = (uint32_t)(int32_t)(int8_t)load8(addr);
            else CPU.r[rd] = (uint32_t)(int32_t)(int16_t)load16(addr);
        } else {
            if (op == 1) store16(addr, CPU.r[rd]);
            else if (op == 2) { CPU.r[rd] = load32(addr); CPU.r[rd + 1] = load32(addr + 4); }
            else if (op == 3) { store32(addr, CPU.r[rd]); store32(addr + 4, CPU.r[rd + 1]); }
        }
        if (!p) addr = u ? base + off : base - off;
        if ((!p || w) && rn != 15) CPU.r[rn] = addr;
        return 1;
    }
    /* ldm/stm */
    if ((insn & 0x0E000000u) == 0x08000000u) {
        int rn = (insn >> 16) & 15, p = (insn >> 24) & 1, u = (insn >> 23) & 1, w = (insn >> 21) & 1, l = (insn >> 20) & 1;
        uint32_t addr = CPU.r[rn], list = insn & 0xFFFF;
        int n = 0; for (int i = 0; i < 16; i++) if (list & (1u << i)) n++;
        uint32_t start = u ? (p ? addr + 4 : addr) : (p ? addr - (uint32_t)n * 4 : addr - (uint32_t)n * 4 + 4);
        if (!u && p) start = addr - (uint32_t)n * 4;
        if (!u && !p) start = addr - (uint32_t)n * 4 + 4;
        if (u && p) start = addr + 4;
        if (u && !p) start = addr;
        uint32_t a = start;
        for (int i = 0; i < 16; i++) if (list & (1u << i)) {
            if (l) {
                uint32_t v = load32(a);
                if (i == 15) { CPU.cpsr = (CPU.cpsr & ~0x20u) | ((v & 1) << 5); CPU.r[15] = v & ~1u; }
                else CPU.r[i] = v;
            } else store32(a, CPU.r[i]);
            a += 4;
        }
        if (w) CPU.r[rn] = u ? CPU.r[rn] + (uint32_t)n * 4 : CPU.r[rn] - (uint32_t)n * 4;
        return 1;
    }
    /* clz */
    if ((insn & 0x0FFF0FF0u) == 0x016F0F10u) {
        int rd = (insn >> 12) & 15, rm = insn & 15;
        uint32_t v = CPU.r[rm];
        CPU.r[rd] = v ? (uint32_t)__builtin_clz(v) : 32u;
        return 1;
    }
    /* umull / umlal / smull / smlal */
    if ((insn & 0x0F8000F0u) == 0x00800090u) {
        int rdhi = (insn >> 16) & 15, rdlo = (insn >> 12) & 15, rs = (insn >> 8) & 15, rm = insn & 15;
        int sig = (insn >> 22) & 1, acc = (insn >> 21) & 1, s = (insn >> 20) & 1;
        uint64_t res = sig
            ? (uint64_t)((int64_t)(int32_t)CPU.r[rm] * (int64_t)(int32_t)CPU.r[rs])
            : ((uint64_t)CPU.r[rm] * (uint64_t)CPU.r[rs]);
        if (acc) res += ((uint64_t)CPU.r[rdhi] << 32) | CPU.r[rdlo];
        CPU.r[rdlo] = (uint32_t)res;
        CPU.r[rdhi] = (uint32_t)(res >> 32);
        if (s) CPU.cpsr = (CPU.cpsr & 0x3FFFFFFFu) | ((uint32_t)(res >> 32) & 0x80000000u) | (res == 0 ? 0x40000000u : 0);
        return 1;
    }
    /* mul */
    if ((insn & 0x0FC000F0u) == 0x00000090u) {
        int rd = (insn >> 16) & 15, rn = (insn >> 12) & 15, rs = (insn >> 8) & 15, rm = insn & 15;
        uint32_t r = CPU.r[rm] * CPU.r[rs] + ((insn & (1u << 21)) ? CPU.r[rn] : 0);
        CPU.r[rd] = r; if (insn & (1u << 20)) set_nz(r); return 1;
    }
    /* data processing */
    if ((insn & 0x0C000000u) == 0) {
        int opc = (insn >> 21) & 15, s = (insn >> 20) & 1, rn = (insn >> 16) & 15, rd = (insn >> 12) & 15;
        int carry = (CPU.cpsr >> 29) & 1;
        uint32_t op2, a = (rn == 15) ? pc_val() : CPU.r[rn];
        if (insn & (1u << 25)) {
            unsigned rot = ((insn >> 8) & 15) * 2;
            op2 = ror32(insn & 0xFF, rot);
            if (rot) carry = (int)(op2 >> 31);
        } else {
            unsigned sh = (insn >> 5) & 3, rm = insn & 15;
            uint32_t val = (rm == 15) ? pc_val() : CPU.r[rm];
            unsigned amt = (insn & (1u << 4)) ? (CPU.r[(insn >> 8) & 15] & 0xFF) : ((insn >> 7) & 31);
            op2 = shift_reg(val, (int)sh, amt, &carry);
        }
        uint32_t r = 0; int logic = 0;
        switch (opc) {
        case 0: r = a & op2; logic = 1; break;
        case 1: r = a ^ op2; logic = 1; break;
        case 2: r = a - op2; if (s) set_nzcv_sub(a, op2, r); break;
        case 3: r = op2 - a; if (s) set_nzcv_sub(op2, a, r); break;
        case 4: r = a + op2; if (s) set_nzcv_add(a, op2, r); break;
        case 5: r = a + op2 + ((CPU.cpsr >> 29) & 1); if (s) set_nzcv_add(a, op2, r); break;
        case 6: r = a - op2 - !((CPU.cpsr >> 29) & 1); if (s) set_nzcv_sub(a, op2, r); break;
        case 7: r = op2 - a - !((CPU.cpsr >> 29) & 1); break;
        case 8: r = a & op2; logic = 1; rd = 16; break; /* TST */
        case 9: r = a ^ op2; logic = 1; rd = 16; break;
        case 10: r = a - op2; if (s) set_nzcv_sub(a, op2, r); rd = 16; break;
        case 11: r = a + op2; if (s) set_nzcv_add(a, op2, r); rd = 16; break;
        case 12: r = a | op2; logic = 1; break;
        case 13: r = op2; logic = 1; break;
        case 14: r = a & ~op2; logic = 1; break;
        case 15: r = ~op2; logic = 1; break;
        }
        if (rd < 16) {
            if (rd == 15) { CPU.cpsr = (CPU.cpsr & ~0x20u) | ((r & 1) << 5); CPU.r[15] = r & ~1u; }
            else CPU.r[rd] = r;
        }
        if (s && logic) { set_nz(r); CPU.cpsr = (CPU.cpsr & ~(1u << 29)) | ((uint32_t)carry << 29); }
        return 1;
    }
    /* movw / movt */
    if ((insn & 0x0FF00000u) == 0x03000000u || (insn & 0x0FF00000u) == 0x03400000u) {
        int rd = (insn >> 12) & 15;
        uint32_t imm = (insn & 0xFFF) | ((insn >> 4) & 0xF000);
        if ((insn & 0x0FF00000u) == 0x03400000u) CPU.r[rd] = (CPU.r[rd] & 0xFFFF) | (imm << 16);
        else CPU.r[rd] = imm;
        return 1;
    }
    if (++Gunk < 8) tl_log_line("a32: arm %#x at %#x not translated", insn, CPU.r[R_PC] - 4);
    if (Gunk > 32) { CPU.r[R_PC] = SENTINEL; return 0; }
    return 1;
}

static int exec_thumb(void)
{
    uint32_t pc = CPU.r[R_PC];
    uint16_t h = (uint16_t)load16(pc);
    /* 32-bit thumb */
    if (thumb_is_32(h)) {
        uint16_t l = (uint16_t)load16(pc + 2);
        uint32_t w = ((uint32_t)h << 16) | l;
        CPU.r[R_PC] = pc + 4;
        /* bl / blx */
        if ((h & 0xF800) == 0xF000 && ((l & 0xC000) == 0xC000 || (l & 0xD000) == 0xC000)) {
            uint32_t s = (h >> 10) & 1, j1 = (l >> 13) & 1, j2 = (l >> 11) & 1;
            uint32_t i1 = !(j1 ^ s), i2 = !(j2 ^ s);
            int32_t off = (int32_t)((s << 24) | (i1 << 23) | (i2 << 22) | ((h & 0x3FF) << 12) | ((l & 0x7FF) << 1));
            off = (off << 7) >> 7;
            CPU.r[R_LR] = (pc + 4) | 1;
            if (!(l & (1u << 12))) { CPU.cpsr &= ~0x20u; CPU.r[R_PC] = (pc + 4 + (uint32_t)off) & ~3u; }
            else CPU.r[R_PC] = (pc + 4 + (uint32_t)off) & ~1u;
            return 1;
        }
        /* b.w */
        if ((h & 0xF800) == 0xF000 && (l & 0xD000) == 0x9000) {
            uint32_t s = (h >> 10) & 1, j1 = (l >> 13) & 1, j2 = (l >> 11) & 1;
            uint32_t i1 = !(j1 ^ s), i2 = !(j2 ^ s);
            int32_t off = (int32_t)((s << 24) | (i1 << 23) | (i2 << 22) | ((h & 0x3FF) << 12) | ((l & 0x7FF) << 1));
            off = (off << 7) >> 7;
            CPU.r[R_PC] = (pc + 4 + (uint32_t)off) & ~1u;
            return 1;
        }
        /* movw/movt */
        if ((h & 0xFBF0) == 0xF240 || (h & 0xFBF0) == 0xF2C0) {
            int rd = (l >> 8) & 0xF;
            uint32_t imm = ((h & 0xF) << 12) | ((h & 0x0400) << 1) | ((l >> 4) & 0xF00) | (l & 0xFF);
            if (h & 0x0080) CPU.r[rd] = (CPU.r[rd] & 0xFFFF) | (imm << 16);
            else CPU.r[rd] = imm;
            return 1;
        }
        /* ldr.w [pc, #imm] */
        if ((h & 0xFF7F) == 0xF85F) {
            int rt = (l >> 12) & 0xF; uint32_t imm = l & 0xFFF;
            uint32_t addr = (pc + 4) & ~3u;
            addr = (h & 0x80) ? addr + imm : addr - imm;
            CPU.r[rt] = load32(addr);
            return 1;
        }
        /* dmb / dsb / isb */
        if ((h & 0xFFF0) == 0xF3B0) return 1;
        /* ldrd / strd  1110100 P U 1 W L Rn */
        if ((h & 0xFE40) == 0xE840) {
            int rn = h & 0xF, P = (h >> 8) & 1, U = (h >> 7) & 1, W = (h >> 5) & 1, Lbit = (h >> 4) & 1;
            int rt = (l >> 12) & 0xF, rt2 = (l >> 8) & 0xF;
            uint32_t imm = (uint32_t)(l & 0xFF) * 4, base = CPU.r[rn];
            uint32_t addr = P ? (U ? base + imm : base - imm) : base;
            if (Lbit) { CPU.r[rt] = load32(addr); CPU.r[rt2] = load32(addr + 4); }
            else { store32(addr, CPU.r[rt]); store32(addr + 4, CPU.r[rt2]); }
            if ((!P || W) && rn != 15) CPU.r[rn] = U ? base + imm : base - imm;
            return 1;
        }
        /* ldmia/stmia.w 1110100010WL, ldmdb/stmdb.w 1110100100WL (push.w / pop.w) */
        if ((h & 0xFF80) == 0xE880 || (h & 0xFF80) == 0xE900) {
            int rn = h & 0xF, W = (h >> 5) & 1, Lbit = (h >> 4) & 1, up = ((h & 0xFF80) == 0xE880);
            uint32_t list = l, n = 0;
            for (int i = 0; i < 16; i++) if (list & (1u << i)) n++;
            uint32_t a = up ? CPU.r[rn] : CPU.r[rn] - n * 4;
            for (int i = 0; i < 16; i++) if (list & (1u << i)) {
                if (Lbit) {
                    uint32_t v = load32(a);
                    if (i == 15) { CPU.cpsr = (CPU.cpsr & ~0x20u) | ((v & 1) << 5); CPU.r[15] = v & ~1u; }
                    else CPU.r[i] = v;
                } else store32(a, CPU.r[i]);
                a += 4;
            }
            if (W) CPU.r[rn] = up ? CPU.r[rn] + n * 4 : CPU.r[rn] - n * 4;
            return 1;
        }
        /* ldr/str.w [Rn, Rm, lsl #shift]  (bit7 of hw1 clear) */
        if ((h & 0xFE80) == 0xF800 && (l & 0x0FC0) == 0) {
            int rn = h & 0xF, rt = (l >> 12) & 0xF, rm = l & 0xF;
            int Lbit = (h >> 4) & 1, size = (h >> 5) & 3, sh = (l >> 4) & 3;
            uint32_t addr = CPU.r[rn] + (CPU.r[rm] << sh);
            if (Lbit) {
                if (size == 2) CPU.r[rt] = load32(addr);
                else if (size == 1) CPU.r[rt] = load16(addr);
                else CPU.r[rt] = load8(addr);
            } else {
                if (size == 2) store32(addr, CPU.r[rt]);
                else if (size == 1) store16(addr, CPU.r[rt]);
                else store8(addr, CPU.r[rt]);
            }
            return 1;
        }
        /* ldr/str.w [Rn, #imm12]  (bit7 of hw1 set: F88..F8D) */
        if ((h & 0xFE80) == 0xF880) {
            int rn = h & 0xF, rt = (l >> 12) & 0xF, Lbit = (h >> 4) & 1;
            uint32_t imm = l & 0xFFF, addr = CPU.r[rn] + imm;
            int size = (h >> 5) & 3;
            if (Lbit) {
                if (size == 2) CPU.r[rt] = load32(addr);
                else if (size == 1) CPU.r[rt] = load16(addr);
                else CPU.r[rt] = load8(addr);
            } else {
                if (size == 2) store32(addr, CPU.r[rt]);
                else if (size == 1) store16(addr, CPU.r[rt]);
                else store8(addr, CPU.r[rt]);
            }
            return 1;
        }
        /* data-processing w/ modified imm */
        if ((h & 0xFA00) == 0xF000) {
            int rd = (l >> 8) & 0xF, rn = h & 0xF, op = (h >> 4) & 0xF;
            uint32_t imm8 = l & 0xFF, i = (h >> 10) & 1, imm3 = (l >> 12) & 7;
            uint32_t imm12 = (i << 11) | (imm3 << 8) | imm8, op2;
            if ((imm12 >> 10) == 0) {
                unsigned t = (imm12 >> 8) & 3;
                if (t == 0) op2 = imm8;
                else if (t == 1) op2 = imm8 | (imm8 << 16);
                else if (t == 2) op2 = (imm8 << 8) | (imm8 << 24);
                else op2 = imm8 * 0x01010101u;
            } else {
                unsigned rot = (imm12 >> 7) & 0x1F; uint32_t un = (1u << 7) | (imm12 & 0x7F);
                op2 = ror32(un, rot);
            }
            uint32_t a = CPU.r[rn], r = 0;
            if (op == 2) r = a - op2;
            else if (op == 4) r = a + op2;
            else if (op == 0) r = a & op2;
            else if (op == 8) r = a ^ op2;
            else if (op == 10) r = a | op2;
            else if (op == 13) r = op2; /* MOV */
            else if (op == 3) r = op2 - a;
            else { tl_log_line("a32: thumb2 dp op %d at %#x", op, pc); r = op2; }
            if (rd != 15) CPU.r[rd] = r;
            return 1;
        }
        if (++Gunk < 8) tl_log_line("a32: thumb32 %#x at %#x not translated", w, pc);
        if (Gunk > 32) { CPU.r[R_PC] = SENTINEL; return 0; }
        return 1;
    }
    CPU.r[R_PC] = pc + 2;
    /* cbz / cbnz */
    if ((h & 0xF500) == 0xB100) {
        int rn = h & 7, nz = (h >> 11) & 1;
        uint32_t imm = (uint32_t)(((h >> 3) & 0x1F) | ((h >> 4) & 0x40)) << 1;
        int z = CPU.r[rn] == 0;
        if (nz ? !z : z) CPU.r[R_PC] = pc + 4 + imm;
        return 1;
    }
    /* it */
    if ((h & 0xFF00) == 0xBF00 && (h & 0xF)) {
        ITcond = (uint8_t)((h >> 4) & 0xF);
        ITmask = (uint8_t)((h & 0xF) << 4);
        ITn = 0;
        uint8_t m = (uint8_t)(h & 0xF);
        while (m) { ITn++; m = (uint8_t)((m << 1) & 0xF); }
        return 1;
    }
    /* 16-bit */
    if ((h & 0xF800) == 0x0000 || (h & 0xF800) == 0x0800 || (h & 0xF800) == 0x1000) {
        int rd = h & 7, rm = (h >> 3) & 7, amt = (h >> 6) & 31, op = (h >> 11) & 3;
        int c = 0; CPU.r[rd] = shift_reg(CPU.r[rm], op == 0 ? 0 : op == 1 ? 1 : 2, amt ? amt : (op ? 32 : 0), &c);
        set_nz(CPU.r[rd]); return 1;
    }
    if ((h & 0xFC00) == 0x1800) {
        int rd = h & 7, rn = (h >> 3) & 7, rm = (h >> 6) & 7;
        uint32_t r = (h & 0x200) ? CPU.r[rn] - CPU.r[rm] : CPU.r[rn] + CPU.r[rm];
        if (h & 0x200) set_nzcv_sub(CPU.r[rn], CPU.r[rm], r); else set_nzcv_add(CPU.r[rn], CPU.r[rm], r);
        CPU.r[rd] = r; return 1;
    }
    if ((h & 0xFC00) == 0x1C00) {
        int rd = h & 7, rn = (h >> 3) & 7, imm = (h >> 6) & 7;
        uint32_t r = (h & 0x200) ? CPU.r[rn] - imm : CPU.r[rn] + imm;
        if (h & 0x200) set_nzcv_sub(CPU.r[rn], imm, r); else set_nzcv_add(CPU.r[rn], imm, r);
        CPU.r[rd] = r; return 1;
    }
    if ((h & 0xE000) == 0x2000) {
        int rd = (h >> 8) & 7, imm = h & 0xFF, op = (h >> 11) & 3;
        if (op == 0) { CPU.r[rd] = imm; set_nz(imm); }
        else if (op == 1) { uint32_t r = CPU.r[rd] - imm; set_nzcv_sub(CPU.r[rd], imm, r); }
        else if (op == 2) { uint32_t r = CPU.r[rd] + imm; set_nzcv_add(CPU.r[rd], imm, r); CPU.r[rd] = r; }
        else { uint32_t r = CPU.r[rd] - imm; set_nzcv_sub(CPU.r[rd], imm, r); CPU.r[rd] = r; }
        return 1;
    }
    if ((h & 0xFC00) == 0x4000) {
        int rd = h & 7, rm = (h >> 3) & 7, op = (h >> 6) & 15;
        uint32_t a = CPU.r[rd], b = CPU.r[rm], r = 0;
        switch (op) {
        case 0: r = a & b; break; case 1: r = a ^ b; break;
        case 2: r = shift_reg(a, 0, b & 0xFF, NULL); break;
        case 3: r = shift_reg(a, 1, b & 0xFF, NULL); break;
        case 4: r = shift_reg(a, 2, b & 0xFF, NULL); break;
        case 5: r = a + b + ((CPU.cpsr >> 29) & 1); break;
        case 6: r = a - b - !((CPU.cpsr >> 29) & 1); break;
        case 7: r = shift_reg(a, 3, b & 0xFF, NULL); break;
        case 8: r = a & b; set_nz(r); return 1;
        case 9: r = -b; break;
        case 10: r = a - b; set_nzcv_sub(a, b, r); return 1;
        case 11: r = a + b; set_nzcv_add(a, b, r); return 1;
        case 12: r = a | b; break; case 13: r = a * b; break;
        case 14: r = a & ~b; break; case 15: r = ~b; break;
        }
        CPU.r[rd] = r; set_nz(r); return 1;
    }
    if ((h & 0xFC00) == 0x4400) {
        int rd = (h & 7) | ((h >> 4) & 8), rm = (h >> 3) & 15, op = (h >> 8) & 3;
        uint32_t a = (rd == 15) ? pc_val() : CPU.r[rd], b = (rm == 15) ? pc_val() : CPU.r[rm];
        if (op == 0) CPU.r[rd] = a + b;
        else if (op == 1) { uint32_t r = a - b; set_nzcv_sub(a, b, r); }
        else if (op == 2) { if (rd == 15) { CPU.cpsr = (CPU.cpsr & ~0x20u) | ((b & 1) << 5); CPU.r[15] = b & ~1u; } else CPU.r[rd] = b; }
        else {
            if (h & 0x80) CPU.r[R_LR] = (pc + 2) | 1u; /* BLX Rm */
            CPU.cpsr = (CPU.cpsr & ~0x20u) | ((b & 1) << 5);
            CPU.r[R_PC] = b & ~1u;
        }
        return 1;
    }
    if ((h & 0xF800) == 0x4800) { CPU.r[(h >> 8) & 7] = load32(((pc + 4) & ~3u) + (uint32_t)(h & 0xFF) * 4); return 1; }
    if ((h & 0xF200) == 0x5000) {
        int rd = h & 7, rn = (h >> 3) & 7, rm = (h >> 6) & 7, l = (h >> 11) & 1, b = (h >> 10) & 1;
        uint32_t addr = CPU.r[rn] + CPU.r[rm];
        if (l) CPU.r[rd] = b ? load8(addr) : load32(addr);
        else if (b) store8(addr, CPU.r[rd]); else store32(addr, CPU.r[rd]);
        return 1;
    }
    if ((h & 0xF200) == 0x5200) {
        int rd = h & 7, rn = (h >> 3) & 7, rm = (h >> 6) & 7, op = (h >> 10) & 3;
        uint32_t addr = CPU.r[rn] + CPU.r[rm];
        if (op == 0) store16(addr, CPU.r[rd]);
        else if (op == 1) CPU.r[rd] = (uint32_t)(int32_t)(int8_t)load8(addr);
        else if (op == 2) CPU.r[rd] = load16(addr);
        else CPU.r[rd] = (uint32_t)(int32_t)(int16_t)load16(addr);
        return 1;
    }
    if ((h & 0xE000) == 0x6000) {
        int rd = h & 7, rn = (h >> 3) & 7, imm = ((h >> 6) & 31) * ((h & 0x1000) ? 1 : 4);
        int l = (h >> 11) & 1, b = (h >> 12) & 1;
        uint32_t addr = CPU.r[rn] + (uint32_t)imm;
        if (l) CPU.r[rd] = b ? load8(addr) : load32(addr);
        else if (b) store8(addr, CPU.r[rd]); else store32(addr, CPU.r[rd]);
        return 1;
    }
    if ((h & 0xF000) == 0x8000) {
        int rd = h & 7, rn = (h >> 3) & 7, imm = ((h >> 6) & 31) * 2, l = (h >> 11) & 1;
        uint32_t addr = CPU.r[rn] + (uint32_t)imm;
        if (l) CPU.r[rd] = load16(addr); else store16(addr, CPU.r[rd]);
        return 1;
    }
    if ((h & 0xF000) == 0x9000) {
        int rd = (h >> 8) & 7, l = (h >> 11) & 1; uint32_t addr = CPU.r[R_SP] + (uint32_t)(h & 0xFF) * 4;
        if (l) CPU.r[rd] = load32(addr); else store32(addr, CPU.r[rd]);
        return 1;
    }
    if ((h & 0xF000) == 0xA000) {
        int rd = (h >> 8) & 7;
        CPU.r[rd] = ((h & 0x800) ? CPU.r[R_SP] : ((pc + 4) & ~3u)) + (uint32_t)(h & 0xFF) * 4;
        return 1;
    }
    if ((h & 0xFF00) == 0xB000) {
        uint32_t imm = (uint32_t)(h & 0x7F) * 4;
        CPU.r[R_SP] = (h & 0x80) ? CPU.r[R_SP] - imm : CPU.r[R_SP] + imm;
        return 1;
    }
    if ((h & 0xFF00) == 0xB200) {
        int rd = h & 7, rm = (h >> 3) & 7, op = (h >> 6) & 3;
        uint32_t v = CPU.r[rm];
        if (op == 0) CPU.r[rd] = (uint32_t)(int32_t)(int16_t)(uint16_t)v;
        else if (op == 1) CPU.r[rd] = (uint32_t)(int32_t)(int8_t)(uint8_t)v;
        else if (op == 2) CPU.r[rd] = v & 0xFFFFu;
        else CPU.r[rd] = v & 0xFFu;
        return 1;
    }
    if ((h & 0xFF00) == 0xBA00) {
        int rd = h & 7, rm = (h >> 3) & 7, op = (h >> 6) & 3;
        uint32_t v = CPU.r[rm];
        if (op == 0) CPU.r[rd] = __builtin_bswap32(v);
        else if (op == 1) CPU.r[rd] = ((v & 0x00FF00FFu) << 8) | ((v >> 8) & 0x00FF00FFu);
        else CPU.r[rd] = (uint32_t)(int32_t)(int16_t)(((v & 0xFFu) << 8) | ((v >> 8) & 0xFFu));
        return 1;
    }
    if ((h & 0xF600) == 0xB400) {
        unsigned list = h & 0xFF; int lr = (h >> 8) & 1, l = (h >> 11) & 1;
        if (!l) {
            if (lr) { CPU.r[R_SP] -= 4; store32(CPU.r[R_SP], CPU.r[R_LR]); }
            for (int i = 7; i >= 0; i--) if (list & (1u << i)) { CPU.r[R_SP] -= 4; store32(CPU.r[R_SP], CPU.r[i]); }
        } else {
            for (int i = 0; i < 8; i++) if (list & (1u << i)) { CPU.r[i] = load32(CPU.r[R_SP]); CPU.r[R_SP] += 4; }
            if (lr) { uint32_t v = load32(CPU.r[R_SP]); CPU.r[R_SP] += 4; CPU.cpsr = (CPU.cpsr & ~0x20u) | ((v & 1) << 5); CPU.r[R_PC] = v & ~1u; }
        }
        return 1;
    }
    if ((h & 0xF000) == 0xC000) {
        int rn = (h >> 8) & 7, l = (h >> 11) & 1; unsigned list = h & 0xFF;
        uint32_t a = CPU.r[rn];
        for (int i = 0; i < 8; i++) if (list & (1u << i)) {
            if (l) CPU.r[i] = load32(a); else store32(a, CPU.r[i]);
            a += 4;
        }
        if (!l || !(list & (1u << rn))) CPU.r[rn] = a;
        return 1;
    }
    if ((h & 0xF000) == 0xD000 && ((h >> 8) & 0xF) < 14) {
        if (cond_ok((h >> 8) & 0xF)) CPU.r[R_PC] = pc + 4 + (uint32_t)(int8_t)(h & 0xFF) * 2;
        return 1;
    }
    if ((h & 0xF800) == 0xE000) { CPU.r[R_PC] = pc + 4 + (uint32_t)((int16_t)((h & 0x7FF) << 5) >> 4); return 1; }
    if ((h & 0xFF00) == 0xDF00) { tl_log_line("a32: thumb svc #%u", h & 0xFF); return 1; }
    if (++Gunk < 8) tl_log_line("a32: thumb %#x at %#x not translated", h, pc);
    if (Gunk > 32) { CPU.r[R_PC] = SENTINEL; return 0; }
    return 1;
}

static int32_t a32_call_inner(uint32_t pc, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3)
{
    uint32_t save[16]; uint32_t cpsr = CPU.cpsr;
    uint32_t sp = CPU.r[R_SP];
    memcpy(save, CPU.r, sizeof(save));
    memset(CPU.r, 0, sizeof(CPU.r));
    CPU.r[0] = r0; CPU.r[1] = r1; CPU.r[2] = r2; CPU.r[3] = r3;
    CPU.r[R_SP] = (sp >= GHEAP && sp <= GSTACK) ? sp : GSTACK;
    CPU.r[R_LR] = SENTINEL;
    CPU.r[R_PC] = pc & ~1u;
    CPU.cpsr = (pc & 1) ? 0x20 : 0;
    Gunk = 0;
    for (int n = 0; n < 200000000; n++) {
        if (!exec_one()) break;
        if (CPU.r[R_PC] == SENTINEL) break;
    }
    int32_t r = (int32_t)CPU.r[0];
    memcpy(CPU.r, save, sizeof(save)); CPU.cpsr = cpsr;
    return r;
}

int32_t tl_a32_call(uint32_t pc, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3)
{
    int nested = Gdepth++;
    if (!nested) pthread_mutex_lock(&Glk);
    int32_t r = a32_call_inner(pc, r0, r1, r2, r3);
    if (--Gdepth == 0) pthread_mutex_unlock(&Glk);
    return r;
}

static void *a32_thread(void *p)
{
    a32_tramp *t = p;
    tl_a32_call(t->pc, t->arg, 0, 0, 0);
    free(t);
    return NULL;
}

int32_t tl_a32_jni_onload(tl_lib *L)
{
    void *p = tl_a32_sym(L, "JNI_OnLoad");
    if (!p) return 0;
    return tl_a32_call(tl_a32_va(p), JNI_VM, 0, 0, 0);
}

bool tl_a32_init(tl_lib *L)
{
    struct a32_mapped *m = meta(L);
    if (!m) return true;
    if (m->init) tl_a32_call(m->init, 0, 0, 0, 0);
    if (m->init_array && m->init_arraysz) {
        uint32_t cnt = m->init_arraysz / 4u;
        for (uint32_t i = 0; i < cnt; i++) {
            uint32_t fn = load32(m->init_array + i * 4u);
            if (fn && fn != ~0u) tl_a32_call(fn, 0, 0, 0, 0);
        }
    }
    return true;
}

bool tl_a32_jni_native(void *fn, dvm_method *m, jobj *self, const jvalue *params, jvalue *ret)
{
    uint32_t pc = tl_a32_va(fn);
    uint32_t r0 = JNI_ENV;
    uint32_t r1 = (m->flags & 8) ? to_h(m->cls->jc->mirror) : to_h(self);
    uint32_t r2 = 0, r3 = 0;
    uint32_t extra[16]; int ne = 0;
    int ng = 2; /* env, this/class already in r0 r1 */
    uint32_t rs[4] = { r0, r1, 0, 0 };
    for (int i = 0; i < m->nparams; i++) {
        char k = m->shorty[1 + i];
        uint32_t lo, hi = 0; int wide = 0;
        if (k == 'J' || k == 'D') { wide = 1; lo = (uint32_t)params[i].j; hi = (uint32_t)(params[i].j >> 32); }
        else if (k == 'F') lo = (uint32_t)params[i].i;
        else if (k == 'L' || k == '[') lo = to_h(params[i].l);
        else lo = (uint32_t)params[i].i;
        if (ng < 4) rs[ng++] = lo; else extra[ne++] = lo;
        if (wide) { if (ng < 4) rs[ng++] = hi; else extra[ne++] = hi; }
    }
    /* push extras */
    uint32_t sp = GSTACK;
    for (int i = ne - 1; i >= 0; i--) { sp -= 4; store32(sp, extra[i]); }
    uint32_t save_sp = CPU.r[R_SP];
    int32_t r = tl_a32_call(pc, rs[0], rs[1], rs[2], rs[3]);
    (void)save_sp;
    char rk = m->shorty[0];
    if (rk == 'L' || rk == '[') ret->l = from_h((uint32_t)r);
    else if (rk == 'Z') { ret->j = 0; ret->z = (uint8_t)r; }
    else if (rk == 'J' || rk == 'D') ret->j = (int64_t)(uint32_t)r;
    else ret->i = r;
    return !tl_jni_pending();
}