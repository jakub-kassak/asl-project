CC=gcc
CFLAGS=
TARGET=main

all: $(TARGET)

$(TARGET): main.c
	mkdir -p build
	$(CC) $(CFLAGS) -o ./build/$(TARGET) main.c

run: $(TARGET)
	./build/$(TARGET)

clean:
	rm -f ./build/*