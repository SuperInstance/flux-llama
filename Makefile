CC=gcc
CFLAGS=-std=c11 -Wall -O2

all: flux-llama

standalone: src/flux_llama.c
	$(CC) $(CFLAGS) -DFLUX_STANDALONE -o flux-llama $< -lm

clean:
	rm -f flux-llama

.PHONY: all standalone clean
