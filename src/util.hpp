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
template<typename T>
class arr {
    pycarray_t<T>& a;

    template<size_t N>
    using array_ref = T(&)[N];

public:
    arr(pycarray_t<T>& a) : a(a) {}

    operator T const*() { ensure1(a); return a.template unchecked<1>().data(0); }
    operator T *() { ensure1(a); return a.template mutable_unchecked<1>().mutable_data(0); }

    operator const T **() {
        auto au = a.template unchecked<2>();
        const T** r = (const T**)malloc(sizeof(T*) * au.shape(0));
        for (int i = 0; i < au.shape(0); i++) {
            r[i] = au.data(i, 0);
        }
        return r;
    }

    operator T **() {
        auto au = a.template mutable_unchecked<2>();
        T** r = (T**)malloc(sizeof(T*) * au.shape(0));
        for (int i = 0; i < au.shape(0); i++) {
            r[i] = au.mutable_data(i, 0);
        }
        return r;
    }

    template<size_t N>
    operator array_ref<N>() {
        ensure1(a);
        auto au = a.template mutable_unchecked<1>();
        if (au.size() != N) {
            throw std::runtime_error("Array size mismatch: expected " + std::to_string(N) + ", got " + std::to_string(au.size()));
        }
        return reinterpret_cast<array_ref<N>>(*au.mutable_data(0));
    }
    template<size_t N>
    void copy_to(T (&dest)[N]) {
        auto& src_arr = static_cast<array_ref<N>>(*this);
        std::copy(std::begin(src_arr), std::end(src_arr), dest);
    }

    // operator double3 () {
    //     ensure1(a);
    //     auto au = a.unchecked<1>();
    //     return make_double3(au(0), au(1), au(2));
    //     // FIXME: make it mutable
    // }
};

using arrd = arr<double>;
using arri = arr<int>;


class list_str {
    std::vector<const char*> a;
public:
    list_str(std::vector<const char*>& a) : a(a) {}

    operator char const* const*() {
        return a.data();
    }

    operator char**() {
        char** r = (char**)malloc(sizeof(char*) * a.size());
        for (int i = 0; i < a.size(); i++) {
            r[i] = (char*)a[i];
        }
        return r;
    }
};
