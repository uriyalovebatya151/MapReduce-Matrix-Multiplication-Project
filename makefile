# Compiler and flags
CXX = g++
CXXFLAGS = -std=c++11 -Wall -Wextra -pedantic -pthread

# Source files
SOURCES = MapReduceClient.cpp  MapReduceFramework.cpp

# Object files
OBJECTS = $(SOURCES:.cpp=.o)

# Executable name
EXECUTABLE = matrix_multiply

# Default target to build the executable
all: $(EXECUTABLE)

# Rule to link the object files into an executable
$(EXECUTABLE): $(OBJECTS)
	$(CXX) $(CXXFLAGS) -o $@ $(OBJECTS)

# Rule to compile the C++ source files into object files
%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

# Rule to clean up the build files
clean:
	rm -f $(OBJECTS) $(EXECUTABLE)

# Phony targets (not actual files)
.PHONY: all clean
