/*
 * fuzz.c
 *
 * A simple mutation-based fuzzer to compare fast_float_strtod_len vs strtod.
 * It generates random byte strings (mostly ASCII) plus a few structured
 * "float-ish" templates, then compares:
 *   - end pointer offset
 *   - parsed double value (bitwise equality for normal numbers)
 *
 * Build:
 *   cc -O2 -Wall -Wextra -pedantic fuzz_fast_float_strtod.c \
 *      fast_float_strtod.o -o fuzz
 *
 * Run:
 *   ./fuzz --iters 5000000 --max-len 128 --seed 1
 *
 * If it finds a mismatch, it prints the case and exits non-zero.
 */

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fast_float_strtod.h"

struct cfg {
    uint64_t iters;
    size_t max_len;
    uint64_t seed;
};

static uint64_t
rng_next(uint64_t *st)
{
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * 2685821657736338717ULL;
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
    uint64_t r = rng_next(st);
    return lo + (size_t)(r % span);
}

static void
usage(const char *argv0)
{
    fprintf(stderr,
        "Usage: %s [options]\n"
        "  --iters N      iterations (default 5000000)\n"
        "  --max-len N    max input length (default 128)\n"
        "  --seed N       RNG seed (default 1)\n",
        argv0);
}

static void
parse_args(struct cfg *c, int argc, char **argv)
{
    *c = (struct cfg){
        .iters = 5000000,
        .max_len = 128,
        .seed = 1,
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

        if (!strcmp(a, "--iters")) {
            c->iters = strtoull(v, NULL, 10);
        } else if (!strcmp(a, "--max-len")) {
            c->max_len = (size_t)strtoull(v, NULL, 10);
        } else if (!strcmp(a, "--seed")) {
            c->seed = (uint64_t)strtoull(v, NULL, 10);
        } else {
            fprintf(stderr, "unknown option: %s\n", a);
            usage(argv[0]);
            exit(2);
        }
    }

    if (c->max_len < 1)
        c->max_len = 1;
    if (c->iters < 1)
        c->iters = 1;
}

static void
mutate_ascii(char *buf, size_t len, uint64_t *st)
{
    /* random byte flips */
    size_t flips = rng_range(st, 1, 8);
    for (size_t i = 0; i < flips; i++) {
        size_t idx = rng_range(st, 0, len ? (len - 1) : 0);
        uint32_t r = rng_u32(st) % 100;

        if (r < 70) {
            /* digits, signs, dot, exponent chars */
            static const char pool[] =
                "0123456789+-eE.pPnaninfINFA";
            buf[idx] = pool[rng_u32(st) % (sizeof(pool) - 1)];
        } else {
            buf[idx] = (char)(rng_u32(st) & 0x7f);
        }
    }
}

static size_t
emit_template(char *buf, size_t cap, uint64_t *st)
{
    /* A few templates that often exercise edge cases */
    uint32_t t = rng_u32(st) % 10;

    switch (t) {
    case 0: {
        /* mantissa + exponent */
        int n = snprintf(buf, cap, "%s%u.%06uE%+d",
            (rng_u32(st) & 1) ? "-" : "",
            rng_u32(st) % 1000,
            rng_u32(st) % 1000000,
            (int)(rng_u32(st) % 700) - 350);
        return (n > 0) ? (size_t)n : 0;
    }
    case 1: {
        int n = snprintf(buf, cap, "%s0.%09u",
            (rng_u32(st) & 1) ? "-" : "",
            rng_u32(st));
        return (n > 0) ? (size_t)n : 0;
    }
    case 2: {
        /* huge int */
        int n = snprintf(buf, cap, "%s%u%u%u%u",
            (rng_u32(st) & 1) ? "-" : "",
            rng_u32(st), rng_u32(st), rng_u32(st), rng_u32(st));
        return (n > 0) ? (size_t)n : 0;
    }
    case 3:
        return (size_t)snprintf(buf, cap, "nan");
    case 4:
        return (size_t)snprintf(buf, cap, "-nan");
    case 5:
        return (size_t)snprintf(buf, cap, "inf");
    case 6:
        return (size_t)snprintf(buf, cap, "-inf");
    case 7:
        return (size_t)snprintf(buf, cap, "1e309"); /* overflow */
    case 8:
        return (size_t)snprintf(buf, cap, "1e-4000"); /* underflow */
    default: {
        int n = snprintf(buf, cap, "%s%u",
            (rng_u32(st) & 1) ? "-" : "",
            rng_u32(st));
        return (n > 0) ? (size_t)n : 0;
    }
    }
}

static uint64_t
dbl_bits(double x)
{
    uint64_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static void
print_hex(const unsigned char *p, size_t n)
{
    for (size_t i = 0; i < n; i++)
        fprintf(stderr, "%02x", p[i]);
}

int
main(int argc, char **argv)
{
    struct cfg c;
    parse_args(&c, argc, argv);

    uint64_t st = c.seed;
    char *buf = malloc(c.max_len + 1);
    if (!buf) {
        fprintf(stderr, "OOM\n");
        return 2;
    }

    for (uint64_t it = 0; it < c.iters; it++) {
        size_t len;

        if ((rng_u32(&st) % 100) < 40) {
            /* structured */
            len = emit_template(buf, c.max_len + 1, &st);
            if (len > c.max_len)
                len = c.max_len;
        } else {
            /* random-ish ascii */
            len = rng_range(&st, 0, c.max_len);
            for (size_t i = 0; i < len; i++) {
                uint32_t r = rng_u32(&st) % 100;
                if (r < 75) {
                    /* bias toward float-relevant chars */
                    static const char pool[] =
                        "0123456789+-eE. nNaAiIfF";
                    buf[i] = pool[rng_u32(&st) % (sizeof(pool) - 1)];
                } else {
                    buf[i] = (char)(rng_u32(&st) & 0x7f);
                }
            }
            buf[len] = '\0';
        }

        /* occasional mutation pass */
        if ((rng_u32(&st) % 100) < 50 && len > 0)
            mutate_ascii(buf, len, &st);

        buf[len] = '\0'; /* ensure NUL for strtod */

        errno = 0;
        char *e_fast = NULL;
        double a = fast_float_strtod_len(buf, len, &e_fast);

        errno = 0;
        char *e_std = NULL;
        double b = strtod(buf, &e_std);

        size_t ea = e_fast ? (size_t)(e_fast - buf) : 0;
        size_t eb = e_std ? (size_t)(e_std - buf) : 0;

        bool ok = true;

        if (ea != eb) {
            ok = false;
        } else if (isnan(a) && isnan(b)) {
            ok = true;
        } else if (a == 0.0 && b == 0.0) {
            if (signbit(a) != signbit(b))
                ok = false;
        } else {
            /*
             * Prefer bitwise equality; if you expect slight rounding
             * differences, relax this to an ULP check.
             */
            if (dbl_bits(a) != dbl_bits(b))
                ok = false;
        }

        if (!ok) {
            fprintf(stderr, "Mismatch at iter=%" PRIu64 "\n", it);
            fprintf(stderr, "len=%zu\n", len);
            fprintf(stderr, "str=\"%s\"\n", buf);
            fprintf(stderr, "hex=");
            print_hex((const unsigned char *)buf, len);
            fprintf(stderr, "\n");

            fprintf(stderr, "fast: end=%zu val=%.17g bits=%016" PRIx64 "\n",
                ea, a, dbl_bits(a));
            fprintf(stderr, "std : end=%zu val=%.17g bits=%016" PRIx64 "\n",
                eb, b, dbl_bits(b));
            free(buf);
            return 1;
        }
    }

    printf("ok: %" PRIu64 " iterations\n", c.iters);
    free(buf);
    return 0;
}

