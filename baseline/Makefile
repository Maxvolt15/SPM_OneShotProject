CXX = g++
CXXFLAGS = -O3 -std=c++20 -Wall -Wextra -march=native

TARGET = seq
SOURCES = iterative_SpMV.cpp
HEADERS = matrix_generation.hpp utils.hpp

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SOURCES) $(HEADERS)
	$(CXX) $(CXXFLAGS) -I . $(SOURCES) -o $(TARGET)

clean:
	rm -f $(TARGET)
