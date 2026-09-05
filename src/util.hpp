#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/tuple.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace nb = nanobind;

template <typename T>
using pycarray_t = nb::ndarray<T, nb::c_contig, nb::device::cpu>;

template<typename T>
class arr {
    pycarray_t<T>& a;

    template<size_t N>
    using array_ref = T(&)[N];

public:
    arr(pycarray_t<T>& a) : a(a) {}

    operator T const*() { return a.data(); }
    operator T *() { return a.data(); }

    operator const T **() {
        size_t rows = a.shape(0), cols = a.ndim() > 1 ? a.shape(1) : 1;
        const T** r = (const T**)malloc(sizeof(T*) * rows);
        for (size_t i = 0; i < rows; i++) {
            r[i] = a.data() + i * cols;
        }
        return r;
    }

    operator T **() {
        size_t rows = a.shape(0), cols = a.ndim() > 1 ? a.shape(1) : 1;
        T** r = (T**)malloc(sizeof(T*) * rows);
        for (size_t i = 0; i < rows; i++) {
            r[i] = a.data() + i * cols;
        }
        return r;
    }

    template<size_t N>
    operator array_ref<N>() {
        if (a.size() != N) {
            throw std::runtime_error("Array size mismatch: expected " + std::to_string(N) + ", got " + std::to_string(a.size()));
        }
        return reinterpret_cast<array_ref<N>>(*a.data());
    }
    template<size_t N>
    void copy_to(T (&dest)[N]) {
        auto& src_arr = static_cast<array_ref<N>>(*this);
        std::copy(std::begin(src_arr), std::end(src_arr), dest);
    }
};

using arrd = arr<double>;
using arri = arr<int>;


class list_str {
    std::vector<std::string> strs;
    std::vector<const char*> ptrs;
public:
    list_str(const std::vector<std::string>& strs) : strs(strs) {
        for (const auto& s : this->strs) {
            ptrs.push_back(s.c_str());
        }
    }

    operator char const* const*() { return ptrs.data(); }
    operator char**() {
        // Note: caller must not modify the strings
        return const_cast<char**>(ptrs.data());
    }
};


template <typename T>
nb::ndarray<nb::numpy, T> as_ndarray(const T* data, size_t n) {
    return nb::ndarray<nb::numpy, T>((void*)data, {n});
}
