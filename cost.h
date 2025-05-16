#ifndef COST_H_
#define COST_H_

#include <stdint.h>
#include <stdbool.h>

typedef struct operations_s {
    uint64_t algo;
    uint64_t support;

    uint64_t A;
    uint64_t B;
    uint64_t C;
    uint64_t D;
} operations;

extern operations global_operations;

#ifdef COST_ANALYSIS
#define COST_ACTIVE true
#define ALGO_OP(c) global_operations.algo += c
#define SUPPORT_OP(c) global_operations.support += c
#define COST_OP_A(c) global_operations.A += c
#define COST_OP_B(c) global_operations.B += c
#define COST_OP_C(c) global_operations.C += c
#define COST_OP_D(c) global_operations.D += c
#else
#define COST_ACTIVE false
#define ALGO_OP(c)
#define SUPPORT_OP(c)
#define COST_OP_A(c)
#define COST_OP_B(c)
#define COST_OP_C(c)
#define COST_OP_D(c)
#endif

#endif // COST_H_