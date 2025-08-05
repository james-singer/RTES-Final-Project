CC = gcc
CFLAGS = -O2 -Wall -Wextra -pthread
TARGET = v4l2_pipeline
SRC = v4l2_pipeline.c

# Default target
all: $(TARGET)

$(TARGET): $(SRC)
	$(CC) $(CFLAGS) -o $(TARGET) $(SRC) -ljpeg

# Clean build artifacts
clean:
	rm -f $(TARGET) *.ppm

# Run the program (requires root for SCHED_FIFO)
run: $(TARGET)
	sudo ./$(TARGET)
