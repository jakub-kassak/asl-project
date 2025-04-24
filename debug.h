#ifndef DEBUG_H_
#define DEBUG_H_

#ifdef DEBUG
#define PRINT_MINTERM(m) print_minterm(m)
#define DEBUG_PRINT true
#else
#define PRINT_MINTERM(m)
#define DEBUG_PRINT false
#endif

#endif // DEBUG_H_