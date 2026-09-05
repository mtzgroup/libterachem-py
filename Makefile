TeraChem_src ?= ..
include $(TeraChem_src)/make.vars
# PREFIX, BLASINC, CUDAINC, LDBLAS, LDCUDA

SO_SUFFIX := $(or $(shell python3-config --extension-suffix), $(error failed to run python3-config))
LIB_NAME := terachem/__init__$(SO_SUFFIX)

NB_ROOT := $(or $(shell python3 -c "import nanobind, os; print(os.path.dirname(nanobind.__file__))"), $(error failed to locate nanobind))
NB_SRC := $(NB_ROOT)/src/nb_combined.cpp
PYINC := $(shell python3-config --includes)

CXXFLAGS := -O3 -Wall -shared -std=c++17 -fPIC -fvisibility=hidden
INCLUDES := $(PYINC) -I$(NB_ROOT)/include -I$(NB_ROOT)/ext/robin_map/include -I$(PREFIX)/include -I$(BLASINC) -I$(CUDAINC)
NB_CFLAGS := -O3 -std=c++17 -fPIC -fvisibility=hidden -fno-strict-aliasing -ffunction-sections -fdata-sections -DNDEBUG -DNB_COMPACT_ASSERTIONS
LIBS := -Wl,--gc-sections -Wl,--disable-new-dtags -Wl,-rpath,'$$ORIGIN/TeraChem/lib' -L$(PREFIX)/lib -lintbox -lperiodicbox -lgpubox -lcpubox -ltensorbox -lgridbox -ldftbox -lcibox -lthcfitbox -lxc -lm $(LDBLAS) $(LDCUDA)

SRCDIR := src
SRCS := $(shell find $(SRCDIR) -name "*.cpp")
OBJDIR := build
OBJS := $(patsubst $(SRCDIR)/%,$(OBJDIR)/%,$(SRCS:.cpp=.o))
NB_OBJ := $(OBJDIR)/nb_combined.o


all: pre $(LIB_NAME)

$(LIB_NAME): $(OBJS) $(NB_OBJ)
	$(CXX) $(CXXFLAGS) -o $@ $(OBJS) $(NB_OBJ) $(LIBS)

$(OBJDIR)/%.o: $(SRCDIR)/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

$(NB_OBJ): $(NB_SRC)
	@mkdir -p $(dir $@)
	$(CXX) $(NB_CFLAGS) $(PYINC) -I$(NB_ROOT)/include -I$(NB_ROOT)/ext/robin_map/include -c $< -o $@

pre:
	@mkdir -p $(OBJDIR)
	@mkdir -p terachem


clean:
	rm -rf terachem/*.so $(OBJDIR) dist/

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
	python -m hatchling build -t wheel

.PHONY: all pre clean generate wheel
