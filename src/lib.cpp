#include <pybind11/pybind11.h>

#include "intbox.hpp"
#include "gpubox.hpp"
#include "gridbox.hpp"
#include "dftbox.hpp"


PYBIND11_MODULE(terachem, m) {
    m.doc() = "TeraChem pybind11 interface";

    bind_intbox(m);
    bind_gpubox(m);
    bind_gridbox(m);
    bind_dftbox(m);
}
