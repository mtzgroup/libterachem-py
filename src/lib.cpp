#include <pybind11/pybind11.h>

#include "intbox.hpp"
#include "gpubox.hpp"
#include "gridbox.hpp"
#include "dftbox.hpp"
#include "periodicbox.hpp"

#include "types/periodicbox.hpp"

namespace py = pybind11;

PYBIND11_MODULE(terachem, m) {
    m.doc() = "TeraChem pybind11 interface";

    bind_intbox(m);
    bind_gpubox(m);
    bind_gridbox(m);
    bind_dftbox(m);
    bind_periodicbox(m);

    py::module m_types = m.def_submodule("types");
    bind_periodicbox_types(m_types);
}
