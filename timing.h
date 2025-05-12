#ifndef TIMING_H_
#define TIMING_H_

#include <stdint.h>
#include <stdbool.h>

typedef struct timing_s {
    const char *name;
    uint64_t    time;
} timing;

#ifdef TIMING_ANALYSIS
#define TIMING_ACTIVE true
#define TIMING_TRACK(name_str) do {\
  timings[timings_count].name = name_str;\
  timings[timings_count].time = start_tsc();\
  timings_count += 1;\
} while(0)
#define TIMING_CAPACITY 256
#else
#define TIMING_ACTIVE false
#define TIMING_TRACK(name)
#define TIMING_CAPACITY 1
#endif

extern int timings_count;
extern timing timings[TIMING_CAPACITY];

#endif // TIMING_H_