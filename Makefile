TeraChem_src ?= ..
include $(TeraChem_src)/make.vars
# ICPC, PREFIX, BLASINC, CUDAINC, LDBLAS, LDCUDA

SO_SUFFIX := $(or $(shell python3-config --extension-suffix), $(error failed to run python3-config))
ifeq ($(origin CXX), default)
	CXX := $(ICPC)
endif
CXXFLAGS := -O3 -Wall -shared -std=c++17 -fPIC
INCLUDES := $(shell python3 -m pybind11 --includes) -I$(PREFIX)/include -I$(BLASINC) -I$(CUDAINC)
LIBS := -L$(PREFIX)/lib -lintbox -lperiodicbox -lgpubox -lcpubox -ltensorbox -lgridbox -ldftbox -lxc -lm $(LDBLAS) $(LDCUDA)

SRCDIR := src
SRCS := $(wildcard $(SRCDIR)/*.cpp)
OBJDIR := build
OBJS := $(patsubst $(SRCDIR)/%,$(OBJDIR)/%,$(SRCS:.cpp=.o))


all: pre terachem$(SO_SUFFIX)

terachem$(SO_SUFFIX): $(OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $(OBJS) $(LIBS)

$(OBJDIR)/%.o: $(SRCDIR)/%.cpp
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

pre:
	@mkdir -p $(OBJDIR)


clean:
	rm -rf terachem.*.so $(OBJDIR) dist/

generate:
	python -m gen "intbox" "IBox"
	python -m gen "gpubox" "GPUBox"
	python -m gen "gridbox" "GridBox"
	python -m gen "dftbox" "DftBox"

wheel:
	hatch build -t wheel

.PHONY: all pre clean generate wheel
