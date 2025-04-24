CC=gcc
CFLAGS=
TARGET=main

DEPS=debug.h

DEBUG_CFLAGS=-DDEBUG -g

TESTS_SRC=$(shell find tests/ -name "*.c")
TESTS_BLD=$(subst tests/,tests/,$(TESTS_SRC:.c=))
TEST_CFLAGS=$(CFLAGS) -lcriterion

# Create non-existing directories.
dir_guard=@mkdir -p build

all: $(TARGET)

$(TARGET): build/$(TARGET)

build/$(TARGET): $(TARGET).c $(DEPS)
	$(dir_guard)
	$(CC) $(CFLAGS) -o $@ $^

# Compiled to a given dimension.
build/$(TARGET)_%: $(TARGET).c $(DEPS)
	$(dir_guard)
	$(CC) $(CFLAGS) -DDIM=$* -o $@ $^

build/debug_$(TARGET): $(TARGET).c $(DEPS)
	$(dir_guard)
	$(CC) $(CFLAGS) $(DEBUG_CFLAGS) -o build/debug_$(TARGET) $^

run: build/$(TARGET)
	@mkdir -p out
	build/$(TARGET) $(arg)

run-debug: build/debug_$(TARGET)
	@mkdir -p out
	build/debug_$(TARGET) $(arg)

	
# OUTDATED
# tests/%: tests/%.c
# 	$(dir_guard)
# 	$(CC) $(TEST_CFLAGS) -o build/$@ $^

run-tests: $(TESTS_BLD)
	@for test in $^; do ./build/$$test || true; done



clean:
	rm -r build/*