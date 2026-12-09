# streml: plain make build for Linux (g++) and Windows (Rtools / MinGW-w64); CMakeLists.txt builds the same targets.
#   make            -> build/streml, build/streml-sim, build/streml-convert, build/unit_tests
#   make test       -> unit tests, then tests/integration.sh
#   make ARCH=-march=native
CXX ?= g++
ARCH ?= -march=haswell
CXXFLAGS ?= -O3 -DNDEBUG -std=c++17 -fopenmp -Wall -Wextra -Wno-unused-parameter -Wno-sign-compare $(ARCH)
DEFS = -D_FILE_OFFSET_BITS=64 -DSTREML_ZLIB -DSTREML_ZSTD -DSTREML_SQLITE
LIBS = -lz -lzstd -lsqlite3
ifeq ($(OS),Windows_NT)
  EXE = .exe
  LDFLAGS = -static -fopenmp
  LIBS += -lpsapi
else
  EXE =
  LDFLAGS = -fopenmp
  LIBS += -lpthread
endif
B = build
CORE = port util linalg kernels geno engine geno_io pheno kops ld pca reml_core reml_dense reml_pcg reml_slq reml_pairs he sumstats app
OBJ = $(addprefix $(B)/,$(addsuffix .o,$(CORE)))

all: $(B)/streml$(EXE) $(B)/streml-sim$(EXE) $(B)/streml-convert$(EXE) $(B)/unit_tests$(EXE)

$(B)/kernels.o: src/kernels.cpp src/kernels.hpp | $(B)
	$(CXX) $(CXXFLAGS) $(DEFS) -ffast-math -funroll-loops -Isrc -c -o $@ $<
$(B)/%.o: src/%.cpp $(wildcard src/*.hpp) | $(B)
	$(CXX) $(CXXFLAGS) $(DEFS) -Isrc -c -o $@ $<
$(B)/main.o: src/main.cpp $(wildcard src/*.hpp) | $(B)
	$(CXX) $(CXXFLAGS) $(DEFS) -Isrc -c -o $@ $<
$(B)/simulate.o: tools/simulate.cpp $(wildcard src/*.hpp) | $(B)
	$(CXX) $(CXXFLAGS) $(DEFS) -Isrc -c -o $@ $<
$(B)/convert.o: tools/convert.cpp $(wildcard src/*.hpp) | $(B)
	$(CXX) $(CXXFLAGS) $(DEFS) -Isrc -c -o $@ $<
$(B)/unit_tests.o: tests/unit_tests.cpp $(wildcard src/*.hpp) | $(B)
	$(CXX) $(CXXFLAGS) $(DEFS) -Isrc -c -o $@ $<
$(B)/streml$(EXE): $(B)/main.o $(OBJ)
	$(CXX) $(LDFLAGS) -o $@ $^ $(LIBS)
$(B)/streml-sim$(EXE): $(B)/simulate.o $(OBJ)
	$(CXX) $(LDFLAGS) -o $@ $^ $(LIBS)
$(B)/streml-convert$(EXE): $(B)/convert.o $(OBJ)
	$(CXX) $(LDFLAGS) -o $@ $^ $(LIBS)
$(B)/unit_tests$(EXE): $(B)/unit_tests.o $(OBJ)
	$(CXX) $(LDFLAGS) -o $@ $^ $(LIBS)
$(B):
	mkdir -p $(B)
test: all
	$(B)/unit_tests$(EXE)
	bash tests/integration.sh $(B)
clean:
	rm -rf $(B)
.PHONY: all test clean
