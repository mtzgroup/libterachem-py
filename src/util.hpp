#pragma once

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <cuda_runtime.h>

namespace py = pybind11;
template <typename T>
using pycarray_t = py::array_t<T, py::array::c_style | py::array::forcecast>;

template <typename T>
void ensure1(pycarray_t<T>& a) {
    if (a.ndim() > 1)
        a = a.reshape({-1});
}

// For NumPy arrays, we perform implicit memory realignment and reshaping if necessary.
class arrd {
    pycarray_t<double>& a;
public:
    arrd(pycarray_t<double>& a) : a(a) {}

    operator double const*() { ensure1(a); return a.unchecked<1>().data(0); }
    operator double *() { ensure1(a); return a.mutable_unchecked<1>().mutable_data(0); }

    operator double **() {
        auto au = a.mutable_unchecked<2>();
        double** r = (double**)malloc(sizeof(double*) * au.shape(0));
        for (int i = 0; i < au.shape(0); i++) {
            r[i] = au.mutable_data(i, 0);
        }
        return r;
    }

    operator double3 () {
        ensure1(a);
        auto au = a.unchecked<1>();
        return make_double3(au(0), au(1), au(2));
        // FIXME: make it mutable
    }
};

class arri {
    pycarray_t<int>& a;
public:
    arri(pycarray_t<int>& a) : a(a) {}

    operator int const*() { ensure1(a); return a.unchecked<1>().data(0); }
    operator int *() { ensure1(a); return a.mutable_unchecked<1>().mutable_data(0); }
};

class list_str {
    std::vector<const char*> a;
public:
    list_str(std::vector<const char*>& a) : a(a) {}

    operator char const* const*() {
        char** r = (char**)malloc(sizeof(char*) * a.size());
        for (int i = 0; i < a.size(); i++) {
            r[i] = (char*)a[i];
        }
        return r;
    }
};