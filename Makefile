CC?=clang
CFLAGS?=-Wall -ggdb3
LDFLAGS?=-lm

all:
	$(CC) $(CFLAGS) -O2 -o rel-bench bench.c fast_float_strtod.c $(LDFLAGS)
	$(CC) $(CFLAGS) -O2 -o rel-fuzz fuzz.c fast_float_strtod.c $(LDFLAGS)
	$(CC) $(CFLAGS) -O0 -o dbg-bench bench.c fast_float_strtod.c $(LDFLAGS)
	$(CC) $(CFLAGS) -O0 -o dbg-fuzz fuzz.c fast_float_strtod.c $(LDFLAGS)

clean:
	rm -f rel-bench rel-fuzz dbg-bench dbg-fuzz
