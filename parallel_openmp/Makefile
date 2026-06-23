CXX = g++
CXXFLAGS = -O3 -std=c++20 -Wall -Wextra -march=native -fopenmp

TARGET = omp_parallel
SOURCES = iterative_SpMV_openmp.cpp
HEADERS = ../baseline/matrix_generation.hpp ../baseline/utils.hpp

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SOURCES) $(HEADERS)
	$(CXX) $(CXXFLAGS) -I ../baseline/ $(SOURCES) -o $(TARGET)

clean:
	rm -f $(TARGET)
