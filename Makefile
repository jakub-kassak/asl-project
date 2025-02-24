CC=gcc
CFLAGS=
TARGET=main

TESTS_SRC=$(shell find tests/ -name "*.c")
TESTS_BLD=$(subst tests/,tests/,$(TESTS_SRC:.c=))
TEST_CFLAGS=$(CFLAGS) -lcriterion

# Create non-existing directories.
dir_guard=@mkdir -p $(@D)

all: $(TARGET)

$(TARGET): main.c
	$(dir_guard)
	$(CC) $(CFLAGS) -o build/$(TARGET) main.c

run: $(TARGET)
	./build/$(TARGET)

tests/%: tests/%.c
	$(dir_guard)
	$(CC) $(TEST_CFLAGS) -o build/$@ $^

run-tests: $(TESTS_BLD)
	@for test in $^; do ./build/$$test || true; done



clean:
	rm -r build/*