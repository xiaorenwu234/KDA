CC      ?= gcc
CFLAGS  := -shared -fPIC -O2 -Wall -Wextra -I/opt/cuda/targets/x86_64-linux/include
LDFLAGS := -ldl -lpthread -lrt
TARGET  := libcuda_shim.so

all: $(TARGET)

$(TARGET): cuda_shim.c
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

clean:
	rm -f $(TARGET)

.PHONY: all clean