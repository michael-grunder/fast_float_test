/*
 * bench.c
 *
 * Benchmarks:
 *   - fast_float_strtod_len(in, len, &endptr)
 *   - strtod(in, &endptr)
 *
 * It pre-generates a configurable dataset of floating-point strings and their
 * lengths, then runs timed loops over the dataset.
 *
 * Build:
 *   cc -O3 -march=native -DNDEBUG -Wall -Wextra -pedantic \
 *      bench_fast_float_strtod.c fast_float_strtod.o -o bench
 *
 * Run:
 *   ./bench --count 2000000 --min-len 1 --max-len 32 --seed 1 \
 *           --mode mixed --iters 10 --verify 1
 *
 * Notes:
 *   - Dataset entries are NUL-terminated for strtod, but we also store len for
 *     fast_float_strtod_len.
 *   - "verify" does a quick correctness spot-check (not exhaustive).
 *   - Uses CLOCK_MONOTONIC for timing.
 */

#define _GNU_SOURCE
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "fast_float_strtod.h"

#ifndef ARRAY_LEN
#define ARRAY_LEN(a) (sizeof(a) / sizeof((a)[0]))
#endif

struct sample {
    char *s;
    size_t len;
};

struct cfg {
    size_t count;
    size_t iters;
    size_t min_len;
    size_t max_len;
    uint64_t seed;
    const char *mode;   /* mixed | fixed | sci | int | frac */
    int verify;
};

static uint64_t
rng_next(uint64_t *st)
{
    /* xorshift64* */
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * 2685821657736338717ULL;
}

static uint64_t
rng_u64(uint64_t *st)
{
    return rng_next(st);
}

static uint32_t
rng_u32(uint64_t *st)
{
    return (uint32_t)rng_next(st);
}

static size_t
rng_range(uint64_t *st, size_t lo, size_t hi_inclusive)
{
    if (hi_inclusive <= lo)
        return lo;

    uint64_t span = (uint64_t)(hi_inclusive - lo) + 1ULL;
    uint64_t r = rng_u64(st);
    return lo + (size_t)(r % span);
}

//static double
//rng_unit_double(uint64_t *st)
//{
//    /* 53-bit mantissa -> [0,1) */
//    uint64_t r = rng_u64(st);
//    r >>= 11;
//    return (double)r * (1.0 / 9007199254740992.0);
//}

static uint64_t
ns_now(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        perror("clock_gettime");
        exit(1);
    }
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void
die_oom(void)
{
    fprintf(stderr, "OOM\n");
    exit(1);
}

static void *
xmalloc(size_t n)
{
    void *p = malloc(n);
    if (!p)
        die_oom();
    return p;
}

//static char *
//xstrdup(const char *s)
//{
//    size_t n = strlen(s) + 1;
//    char *p = xmalloc(n);
//    memcpy(p, s, n);
//    return p;
//}

static void
usage(const char *argv0)
{
    fprintf(stderr,
        "Usage: %s [options]\n"
        "Options:\n"
        "  --count N        number of strings (default 1000000)\n"
        "  --iters N        benchmark iterations (default 10)\n"
        "  --min-len N      min generated length (default 1)\n"
        "  --max-len N      max generated length (default 32)\n"
        "  --seed N         RNG seed (default 1)\n"
        "  --mode M         mixed|fixed|sci|int|frac (default mixed)\n"
        "  --verify 0|1     quick pre-check vs strtod (default 1)\n",
        argv0);
}

static void
parse_args(struct cfg *c, int argc, char **argv)
{
    *c = (struct cfg){
        .count = 1000000,
        .iters = 10,
        .min_len = 1,
        .max_len = 32,
        .seed = 1,
        .mode = "mixed",
        .verify = 1,
    };

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];

        if (!strcmp(a, "--help") || !strcmp(a, "-h")) {
            usage(argv[0]);
            exit(0);
        }

        if (i + 1 >= argc) {
            fprintf(stderr, "missing value for %s\n", a);
            usage(argv[0]);
            exit(2);
        }

        const char *v = argv[++i];

        if (!strcmp(a, "--count")) {
            c->count = (size_t)strtoull(v, NULL, 10);
        } else if (!strcmp(a, "--iters")) {
            c->iters = (size_t)strtoull(v, NULL, 10);
        } else if (!strcmp(a, "--min-len")) {
            c->min_len = (size_t)strtoull(v, NULL, 10);
        } else if (!strcmp(a, "--max-len")) {
            c->max_len = (size_t)strtoull(v, NULL, 10);
        } else if (!strcmp(a, "--seed")) {
            c->seed = (uint64_t)strtoull(v, NULL, 10);
        } else if (!strcmp(a, "--mode")) {
            c->mode = v;
        } else if (!strcmp(a, "--verify")) {
            c->verify = atoi(v);
        } else {
            fprintf(stderr, "unknown option: %s\n", a);
            usage(argv[0]);
            exit(2);
        }
    }

    if (c->min_len < 1)
        c->min_len = 1;
    if (c->max_len < c->min_len)
        c->max_len = c->min_len;
    if (c->count < 1)
        c->count = 1;
    if (c->iters < 1)
        c->iters = 1;
}

static void
append_char(char *buf, size_t *pos, size_t cap, char ch)
{
    if (*pos + 1 >= cap)
        return;
    buf[(*pos)++] = ch;
    buf[*pos] = '\0';
}

static void
append_uint(char *buf, size_t *pos, size_t cap, uint64_t x)
{
    char tmp[32];
    int n = snprintf(tmp, sizeof(tmp), "%" PRIu64, x);
    if (n <= 0)
        return;
    for (int i = 0; i < n; i++)
        append_char(buf, pos, cap, tmp[i]);
}

//static void
//append_int(char *buf, size_t *pos, size_t cap, int64_t x)
//{
//    char tmp[32];
//    int n = snprintf(tmp, sizeof(tmp), "%" PRId64, x);
//    if (n <= 0)
//        return;
//    for (int i = 0; i < n; i++)
//        append_char(buf, pos, cap, tmp[i]);
//}

static void
append_frac_digits(char *buf, size_t *pos, size_t cap,
                   uint64_t x, size_t digits)
{
    /* append exactly `digits` decimal digits from x (zero-padded) */
    char tmp[64];
    if (digits >= sizeof(tmp))
        digits = sizeof(tmp) - 1;

    for (size_t i = 0; i < digits; i++) {
        tmp[digits - 1 - i] = (char)('0' + (x % 10));
        x /= 10;
    }
    tmp[digits] = '\0';

    for (size_t i = 0; i < digits; i++)
        append_char(buf, pos, cap, tmp[i]);
}

static void
gen_one_fixed(char *buf, size_t cap, uint64_t *st,
              size_t min_len, size_t max_len)
{
    /*
     * Produce something like:
     *   [-]DDD[.ddd]
     * padded/truncated to satisfy max_len (best-effort).
     */
    size_t pos = 0;
    buf[0] = '\0';

    if (rng_u32(st) & 1)
        append_char(buf, &pos, cap, '-');

    /* integer part: 1..(max_len) digits, but keep some room for fraction */
    size_t int_digits = rng_range(st, 1, 12);
    uint64_t intv = rng_u64(st) % 1000000000000ULL; /* 12 digits */
    /* Ensure leading digit non-zero sometimes */
    if (int_digits == 1)
        intv = intv % 10;
    append_uint(buf, &pos, cap, intv);

    if ((rng_u32(st) % 3) != 0) {
        append_char(buf, &pos, cap, '.');
        size_t frac_digits = rng_range(st, 1, 10);
        uint64_t fracv = rng_u64(st) % 10000000000ULL;
        append_frac_digits(buf, &pos, cap, fracv, frac_digits);
    }

    /* If too short, extend with zeros (valid) */
    while (pos + 1 < min_len) {
        /* prefer extending fraction if present */
        append_char(buf, &pos, cap, '0');
    }

    /* If too long, truncate (still NUL-terminated) */
    if (pos > max_len) {
        buf[max_len] = '\0';
    }
}

static void
gen_one_sci(char *buf, size_t cap, uint64_t *st,
            size_t min_len, size_t max_len)
{
    /*
     * Something like:
     *   [-]D.ddd[eE][+-]DD
     */
    size_t pos = 0;
    buf[0] = '\0';

    if (rng_u32(st) & 1)
        append_char(buf, &pos, cap, '-');

    /* mantissa */
    append_char(buf, &pos, cap, (char)('0' + (rng_u32(st) % 10)));
    if ((rng_u32(st) & 1) == 0) {
        append_char(buf, &pos, cap, '.');
        size_t frac_digits = rng_range(st, 0, 12);
        uint64_t fracv = rng_u64(st);
        append_frac_digits(buf, &pos, cap, fracv, frac_digits);
    }

    /* exponent */
    append_char(buf, &pos, cap, (rng_u32(st) & 1) ? 'e' : 'E');
    append_char(buf, &pos, cap, (rng_u32(st) & 1) ? '+' : '-');

    int exp = (int)(rng_u32(st) % 400) - 200; /* -200..199 */
    if (exp < 0)
        exp = -exp;
    append_uint(buf, &pos, cap, (uint64_t)exp);

    while (pos + 1 < min_len)
        append_char(buf, &pos, cap, '0');

    if (pos > max_len)
        buf[max_len] = '\0';
}

static void
gen_one_int(char *buf, size_t cap, uint64_t *st,
            size_t min_len, size_t max_len)
{
    size_t pos = 0;
    buf[0] = '\0';

    if (rng_u32(st) & 1)
        append_char(buf, &pos, cap, '-');

    size_t digits = rng_range(st, 1, 19);
    uint64_t x = rng_u64(st);
    /* Avoid overflow on print by using modulo of 10^digits */
    uint64_t mod = 1;
    for (size_t i = 0; i < digits; i++)
        mod *= 10;
    if (mod != 0)
        x %= mod;

    append_uint(buf, &pos, cap, x);

    while (pos + 1 < min_len)
        append_char(buf, &pos, cap, '0');

    if (pos > max_len)
        buf[max_len] = '\0';
}

static void
gen_one_frac(char *buf, size_t cap, uint64_t *st,
             size_t min_len, size_t max_len)
{
    /* 0.dddd with optional sign */
    size_t pos = 0;
    buf[0] = '\0';

    if (rng_u32(st) & 1)
        append_char(buf, &pos, cap, '-');

    append_char(buf, &pos, cap, '0');
    append_char(buf, &pos, cap, '.');

    size_t digits = rng_range(st, 1, 18);
    uint64_t fracv = rng_u64(st);
    append_frac_digits(buf, &pos, cap, fracv, digits);

    while (pos + 1 < min_len)
        append_char(buf, &pos, cap, '0');

    if (pos > max_len)
        buf[max_len] = '\0';
}

static void
gen_one_mixed(char *buf, size_t cap, uint64_t *st,
              size_t min_len, size_t max_len)
{
    uint32_t r = rng_u32(st) % 100;
    if (r < 55) {
        gen_one_fixed(buf, cap, st, min_len, max_len);
    } else if (r < 80) {
        gen_one_sci(buf, cap, st, min_len, max_len);
    } else if (r < 92) {
        gen_one_int(buf, cap, st, min_len, max_len);
    } else {
        gen_one_frac(buf, cap, st, min_len, max_len);
    }
}

static void
generate_dataset(struct sample *out, const struct cfg *c)
{
    uint64_t st = c->seed;
    size_t cap = c->max_len + 8; /* room for sign/exponent before trunc */
    char *tmp = xmalloc(cap);

    for (size_t i = 0; i < c->count; i++) {
        if (!strcmp(c->mode, "fixed")) {
            gen_one_fixed(tmp, cap, &st, c->min_len, c->max_len);
        } else if (!strcmp(c->mode, "sci")) {
            gen_one_sci(tmp, cap, &st, c->min_len, c->max_len);
        } else if (!strcmp(c->mode, "int")) {
            gen_one_int(tmp, cap, &st, c->min_len, c->max_len);
        } else if (!strcmp(c->mode, "frac")) {
            gen_one_frac(tmp, cap, &st, c->min_len, c->max_len);
        } else {
            gen_one_mixed(tmp, cap, &st, c->min_len, c->max_len);
        }

        size_t len = strnlen(tmp, c->max_len);
        out[i].s = xmalloc(len + 1);
        memcpy(out[i].s, tmp, len);
        out[i].s[len] = '\0';
        out[i].len = len;
    }

    free(tmp);
}

static void
free_dataset(struct sample *s, size_t n)
{
    for (size_t i = 0; i < n; i++)
        free(s[i].s);
    free(s);
}

static int
quick_verify(const struct sample *s, size_t n)
{
    /* Spot-check ~1024 samples */
    size_t step = n / 1024;
    if (step < 1)
        step = 1;

    for (size_t i = 0; i < n; i += step) {
        char *e1 = NULL;
        char *e2 = NULL;

        errno = 0;
        double a = fast_float_strtod_len(s[i].s, s[i].len, &e1);

        errno = 0;
        double b = strtod(s[i].s, &e2);

        /* Compare end pointers: fast parser should match strtod's stop */
        size_t ea = e1 ? (size_t)(e1 - s[i].s) : 0;
        size_t eb = e2 ? (size_t)(e2 - s[i].s) : 0;

        if (ea != eb) {
            fprintf(stderr,
                "verify mismatch endptr: \"%s\" len=%zu ea=%zu eb=%zu\n",
                s[i].s, s[i].len, ea, eb);
            return 0;
        }

        /* Value compare: treat NaN as equal-to-NaN, signed zero too */
        if (isnan(a) && isnan(b))
            continue;

        if (a == 0.0 && b == 0.0) {
            /* check sign of zero matches */
            if (signbit(a) != signbit(b)) {
                fprintf(stderr,
                    "verify mismatch -0: \"%s\"\n", s[i].s);
                return 0;
            }
            continue;
        }

        if (a != b) {
            /* allow tiny relative error only for extreme subnormals */
            double da = fabs(a - b);
            double denom = fmax(fabs(b), 1.0);
            double rel = da / denom;

            if (rel > 1e-15) {
                fprintf(stderr,
                    "verify mismatch val: \"%s\" a=%.17g b=%.17g rel=%.3e\n",
                    s[i].s, a, b, rel);
                return 0;
            }
        }
    }

    return 1;
}

static double
bench_fast(const struct sample *s, size_t n, size_t iters,
           double *sink_sum, size_t *sink_end)
{
    uint64_t t0 = ns_now();
    double sum = 0.0;
    size_t endsum = 0;

    for (size_t k = 0; k < iters; k++) {
        for (size_t i = 0; i < n; i++) {
            char *endp = NULL;
            double v = fast_float_strtod_len(s[i].s, s[i].len, &endp);
            sum += v;
            endsum += (size_t)(endp - s[i].s);
        }
    }

    uint64_t t1 = ns_now();
    *sink_sum = sum;
    *sink_end = endsum;
    return (double)(t1 - t0) * 1e-9;
}

static double
bench_strtod(const struct sample *s, size_t n, size_t iters,
             double *sink_sum, size_t *sink_end)
{
    uint64_t t0 = ns_now();
    double sum = 0.0;
    size_t endsum = 0;

    for (size_t k = 0; k < iters; k++) {
        for (size_t i = 0; i < n; i++) {
            char *endp = NULL;
            double v = strtod(s[i].s, &endp);
            sum += v;
            endsum += (size_t)(endp - s[i].s);
        }
    }

    uint64_t t1 = ns_now();
    *sink_sum = sum;
    *sink_end = endsum;
    return (double)(t1 - t0) * 1e-9;
}

int
main(int argc, char **argv)
{
    struct cfg c;
    parse_args(&c, argc, argv);

    printf("dataset: count=%zu iters=%zu min_len=%zu max_len=%zu seed=%" PRIu64
           " mode=%s\n",
           c.count, c.iters, c.min_len, c.max_len, c.seed, c.mode);

    struct sample *samples = xmalloc(sizeof(*samples) * c.count);

    uint64_t gen0 = ns_now();
    generate_dataset(samples, &c);
    uint64_t gen1 = ns_now();
    printf("generate: %.3f s\n", (double)(gen1 - gen0) * 1e-9);

    if (c.verify) {
        if (!quick_verify(samples, c.count)) {
            fprintf(stderr, "quick verify failed\n");
            free_dataset(samples, c.count);
            return 1;
        }
        printf("verify: ok\n");
    }

    /* Warm-up (cache & branch predictors) */
    {
        double sink1, sink2;
        size_t sinke1, sinke2;
        (void)bench_fast(samples, c.count, 1, &sink1, &sinke1);
        (void)bench_strtod(samples, c.count, 1, &sink2, &sinke2);
    }

    /* Timed runs */
    double fast_sum = 0.0, std_sum = 0.0;
    size_t fast_end = 0, std_end = 0;

    double tf = bench_fast(samples, c.count, c.iters,
                           &fast_sum, &fast_end);
    double ts = bench_strtod(samples, c.count, c.iters,
                             &std_sum, &std_end);

    double total = (double)c.count * (double)c.iters;
    double fast_m = total / tf / 1e6;
    double std_m  = total / ts / 1e6;

    printf("\nresults:\n");
    printf("  fast_float: %.6f s  (%.2f M parses/s)\n", tf, fast_m);
    printf("  strtod    : %.6f s  (%.2f M parses/s)\n", ts, std_m);
    printf("  speedup   : %.2fx\n", ts / tf);

    /* prevent dead-code elimination */
    printf("\n(sinks) fast_sum=%.17g fast_end=%zu\n", fast_sum, fast_end);
    printf("(sinks) std_sum =%.17g std_end =%zu\n", std_sum, std_end);

    free_dataset(samples, c.count);

    return 0;
}
