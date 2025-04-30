#ifndef COST_H_
#define COST_H_

#include <stdint.h>
#include <stdbool.h>

typedef struct operations_s {
    uint64_t algo;
    uint64_t support;
} operations;

extern operations global_operations;

#ifdef COST_ANALYSIS
#define COST_ACTIVE true
#define ALGO_OP(c) global_operations.algo += c
#define SUPPORT_OP(c) global_operations.support += c
#else
#define COST_ACTIVE false
#define ALGO_OP(c)
#define SUPPORT_OP(c)
#endif

#endif // COST_H_