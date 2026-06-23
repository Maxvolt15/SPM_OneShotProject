CXX = mpicxx
CXXFLAGS = -O3 -std=c++20 -Wall -Wextra -march=native -fopenmp

TARGET = mpi_parallel
TARGET_OLD = mpi_parallel_old
SOURCES = iterative_SpMV_mpi.cpp
SOURCES_OLD = iterative_SpMV_mpi_old.cpp
HEADERS = ../baseline/matrix_generation.hpp ../baseline/utils.hpp

.PHONY: all clean

all: $(TARGET) $(TARGET_OLD)

$(TARGET): $(SOURCES) $(HEADERS)
	$(CXX) $(CXXFLAGS) -I ../baseline/ $(SOURCES) -o $(TARGET)

$(TARGET_OLD): $(SOURCES_OLD) $(HEADERS)
	$(CXX) $(CXXFLAGS) -I ../baseline/ $(SOURCES_OLD) -o $(TARGET_OLD)

clean:
	rm -f $(TARGET) $(TARGET_OLD)
