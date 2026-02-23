TeraChem_src ?= ..
include $(TeraChem_src)/make.vars
# ICPC, PREFIX, BLASINC, CUDAINC, LDBLAS, LDCUDA

SO_SUFFIX := $(or $(shell python3-config --extension-suffix), $(error failed to run python3-config))
CUDA_VERSION ?= $(shell nvcc --version 2>/dev/null | sed -n 's/.*release \([0-9][0-9]*\)\.\([0-9][0-9]*\).*/\1.\2/p')
CUDA_MAJOR := $(firstword $(subst ., ,$(CUDA_VERSION)))
LIB_NAME := terachem.cu$(CUDA_MAJOR)$(SO_SUFFIX)
ifeq ($(origin CXX), default)
	CXX := $(ICPC)
endif
CXXFLAGS := -O3 -Wall -shared -std=c++17 -fPIC
INCLUDES := $(shell python3 -m pybind11 --includes) -I$(PREFIX)/include -I$(BLASINC) -I$(CUDAINC)
LIBS := -L$(PREFIX)/lib -lintbox -lperiodicbox -lgpubox -lcpubox -ltensorbox -lgridbox -ldftbox -lcibox -lthcfitbox -lxc -lm $(LDBLAS) $(LDCUDA)

SRCDIR := src
SRCS := $(shell find $(SRCDIR) -name "*.cpp")
OBJDIR := build
OBJS := $(patsubst $(SRCDIR)/%,$(OBJDIR)/%,$(SRCS:.cpp=.o))


all: pre $(LIB_NAME)

$(LIB_NAME): $(OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $(OBJS) $(LIBS)

$(OBJDIR)/%.o: $(SRCDIR)/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

pre:
	@mkdir -p $(OBJDIR)


clean:
	rm -rf terachem.*.so $(OBJDIR) dist/

generate:
	python -m gen box "intbox" "IBox"
	python -m gen box "gpubox" "GPUBox"
	python -m gen box "gridbox" "GridBox"
	python -m gen box "dftbox" "DftBox"
	python -m gen box "periodicbox" "PeriodicBox" --no-jl
	python -m gen box "cibox" "CIBox" --header "dcibox.h" --no-jl
	python -m gen box "thcfitbox" "THCFitBox" --no-jl
	python -m gen lib

wheel:
	hatch build -t wheel

.PHONY: all pre clean generate wheel
