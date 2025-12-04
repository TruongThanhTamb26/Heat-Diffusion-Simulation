CXX := g++
CXXFLAGS := -O3 -std=c++17 -Wall -Wextra -Wpedantic -fopenmp
TARGET := Lab1
SRC := Lab1.cpp
THREADS ?= 12

.PHONY: all build run clean

all: build

build: $(TARGET)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) $< -o $@

run: $(TARGET)
	OMP_NUM_THREADS=$(THREADS) ./$(TARGET)

clean:
	rm -f $(TARGET)
