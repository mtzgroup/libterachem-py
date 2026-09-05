#include <thcfitbox/thcfitbox.h>
#include <nanobind/nanobind.h>

#include "../util.hpp"
#include "thcfitbox.hpp"

namespace nb = nanobind;
using namespace nb::literals;

void bind_thcfitbox_types(nb::module_& pm) {
    nb::module_ m = pm.def_submodule("thcfitbox");

    nb::enum_<THCFitBoxMethod>(m, "THCFitBoxMethod", nb::is_arithmetic())
        .value("PLAIN_LSAO_2C", PLAIN_LSAO_2C)
        .value("PLAIN_LSAO_3C", PLAIN_LSAO_3C)
        .value("PLAIN_LSAO_4C", PLAIN_LSAO_4C);

    nb::enum_<THCFitBoxGridPruneMode>(m, "THCFitBoxGridPruneMode", nb::is_arithmetic())
        .value("NONE", NONE)
        .value("DIAG", DIAG)
        .value("CHOLESKY", CHOLESKY)
        .value("DIAG_THEN_CHOLESKY", DIAG_THEN_CHOLESKY)
        .value("CHOLESKY_THEN_DIAG", CHOLESKY_THEN_DIAG);

    nb::class_<THCFitBox::THCFitBoxParams>(m, "THCFitBoxParams")
        .def(nb::init<>())
        .def("set_defaults", &THCFitBox::THCFitBoxParams::SetDefaults)
        .def_rw("method", &THCFitBox::THCFitBoxParams::method)
        .def_rw("UseTiled3C", &THCFitBox::THCFitBoxParams::UseTiled3C)
        .def_rw("UsePseudoInv", &THCFitBox::THCFitBoxParams::UsePseudoInv)
        .def_rw("PQ_inv_thre", &THCFitBox::THCFitBoxParams::PQ_inv_thre)
        .def_rw("AC_inv_thre", &THCFitBox::THCFitBoxParams::AC_inv_thre)
        .def_rw("GridPruneMode", &THCFitBox::THCFitBoxParams::GridPruneMode)
        .def_rw("GridPruneEps", &THCFitBox::THCFitBoxParams::GridPruneEps)
        .def_rw("GridPruneDiagEps", &THCFitBox::THCFitBoxParams::GridPruneDiagEps)
        .def_rw("GridPruneCholeskyEps", &THCFitBox::THCFitBoxParams::GridPruneCholeskyEps)
        .def_rw("GridPruneIncludeAux", &THCFitBox::THCFitBoxParams::GridPruneIncludeAux)
        .def_rw("FollowTHCBoxPointOrder", &THCFitBox::THCFitBoxParams::FollowTHCBoxPointOrder);
}
