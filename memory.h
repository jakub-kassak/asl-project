#ifndef MEMORY_H_
#define MEMORY_H_

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef MEMORY_ANALYSIS
#define MEMORY_ACTIVE true

static FILE *global_memory_file = NULL;
#define MEMORY_START(arr_name, size) do {\
    global_memory_file = fopen("../out/" arr_name ".trace", "w");\
    if (global_memory_file == NULL) {\
        perror("Error opening file, needs `out` directory");\
        exit(1);\
    }\
    fprintf(global_memory_file, "size: 0x%lx\n", size);\
} while(0)

#define MEMORY_ACCESS(loc) fprintf(global_memory_file, "0x%lx\n", loc)
#define MEMORY_MARKER(mark) fprintf(global_memory_file, "marker-%s\n", mark)
#define MEMORY_DONE(arr_name) fclose(global_memory_file)
#else
#define MEMORY_ACTIVE false
#define MEMORY_START(arr_name, size)
#define MEMORY_ACCESS(loc)
#define MEMORY_MARKER(mark)
#define MEMORY_DONE(arr_name)
#endif

#endif // MEMORY_H_