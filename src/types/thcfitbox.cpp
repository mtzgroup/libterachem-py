#include <thcfitbox/thcfitbox.h>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/native_enum.h>

#include "../util.hpp"
#include "thcfitbox.hpp"

namespace py = pybind11;
using namespace py::literals;

void bind_thcfitbox_types(py::module& pm) {
    py::module m = pm.def_submodule("thcfitbox");

    py::native_enum<THCFitBoxMethod>(m, "THCFitBoxMethod", "enum.IntEnum")
        .value("PLAIN_LSAO_2C", PLAIN_LSAO_2C)
        .value("PLAIN_LSAO_3C", PLAIN_LSAO_3C)
        .value("PLAIN_LSAO_4C", PLAIN_LSAO_4C)
        .finalize();

    py::native_enum<THCFitBoxGridPruneMode>(m, "THCFitBoxGridPruneMode", "enum.IntEnum")
        .value("NONE", NONE)
        .value("DIAG", DIAG)
        .value("CHOLESKY", CHOLESKY)
        .value("DIAG_THEN_CHOLESKY", DIAG_THEN_CHOLESKY)
        .value("CHOLESKY_THEN_DIAG", CHOLESKY_THEN_DIAG)
        .finalize();

    py::class_<THCFitBox::THCFitBoxParams>(m, "THCFitBoxParams")
        .def(py::init<>())
        .def("set_defaults", &THCFitBox::THCFitBoxParams::SetDefaults)
        .def_readwrite("method", &THCFitBox::THCFitBoxParams::method)
        .def_readwrite("UseTiled3C", &THCFitBox::THCFitBoxParams::UseTiled3C)
        .def_readwrite("UsePseudoInv", &THCFitBox::THCFitBoxParams::UsePseudoInv)
        .def_readwrite("PQ_inv_thre", &THCFitBox::THCFitBoxParams::PQ_inv_thre)
        .def_readwrite("AC_inv_thre", &THCFitBox::THCFitBoxParams::AC_inv_thre)
        .def_readwrite("GridPruneMode", &THCFitBox::THCFitBoxParams::GridPruneMode)
        .def_readwrite("GridPruneEps", &THCFitBox::THCFitBoxParams::GridPruneEps)
        .def_readwrite("GridPruneDiagEps", &THCFitBox::THCFitBoxParams::GridPruneDiagEps)
        .def_readwrite("GridPruneCholeskyEps", &THCFitBox::THCFitBoxParams::GridPruneCholeskyEps)
        .def_readwrite("GridPruneIncludeAux", &THCFitBox::THCFitBoxParams::GridPruneIncludeAux)
        .def_readwrite("FollowTHCBoxPointOrder", &THCFitBox::THCFitBoxParams::FollowTHCBoxPointOrder);
}
