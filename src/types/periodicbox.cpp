#include <periodicbox/periodicbox.h>
#include <nanobind/nanobind.h>

#include "../util.hpp"
#include "periodicbox.hpp"

namespace nb = nanobind;
using namespace nb::literals;

void bind_periodicbox_types(nb::module_ &pm) {
    nb::module_ m = pm.def_submodule("periodicbox");

    nb::class_<PeriodicBox::LatticeVector>(m, "LatticeVector")
        .def("__init__", [](PeriodicBox::LatticeVector *self, pycarray_t<double> real_space, pycarray_t<double> reciprocal_space) {
            new (self) PeriodicBox::LatticeVector();
            arrd(real_space).copy_to(self->real_space);
            arrd(reciprocal_space).copy_to(self->reciprocal_space);
        }, nb::arg("real_space"), nb::arg("reciprocal_space"))
        .def_prop_rw(
            "real_space",
            [](const PeriodicBox::LatticeVector &self) { return as_ndarray(self.real_space, 9); },
            [](PeriodicBox::LatticeVector &self, pycarray_t<double> a) { arrd(a).copy_to(self.real_space); }
        )
        .def_prop_rw(
            "reciprocal_space",
            [](const PeriodicBox::LatticeVector &self) { return as_ndarray(self.reciprocal_space, 9); },
            [](PeriodicBox::LatticeVector &self, pycarray_t<double> a) { arrd(a).copy_to(self.reciprocal_space); }
        );

    nb::class_<PeriodicBox::LatticeInfo>(m, "LatticeInfo")
        .def(nb::init<double, double, double, double, double, double, PeriodicBox::LatticeVector, double, double, int>(),
             nb::arg("a"), nb::arg("b"), nb::arg("c"), nb::arg("alpha"), nb::arg("beta"), nb::arg("gamma"), nb::arg("unit_cell"), nb::arg("V_real"), nb::arg("K_min_norm"), nb::arg("dimension"))
        .def_rw("a", &PeriodicBox::LatticeInfo::a)
        .def_rw("b", &PeriodicBox::LatticeInfo::b)
        .def_rw("c", &PeriodicBox::LatticeInfo::c)
        .def_rw("alpha", &PeriodicBox::LatticeInfo::alpha)
        .def_rw("beta", &PeriodicBox::LatticeInfo::beta)
        .def_rw("gamma", &PeriodicBox::LatticeInfo::gamma)
        .def_rw("unit_cell", &PeriodicBox::LatticeInfo::unit_cell)
        .def_rw("V_real", &PeriodicBox::LatticeInfo::V_real)
        .def_rw("K_min_norm", &PeriodicBox::LatticeInfo::K_min_norm)
        .def_rw("dimension", &PeriodicBox::LatticeInfo::dimension)
        .def("calculate_lattice_vector", &PeriodicBox::LatticeInfoMethods::calculate_lattice_vector)
        .def("set_trash_default", &PeriodicBox::LatticeInfoMethods::set_trash_default)
        .def("print", &PeriodicBox::LatticeInfoMethods::print);

    nb::class_<PeriodicBox::PerioidicThreshold>(m, "PerioidicThreshold")
        .def(nb::init<double, double, double>(),
             nb::arg("periodic_orbtial_cutoff"), nb::arg("periodic_charge_cutoff_real"), nb::arg("periodic_charge_cutoff_reciprocal"))
        .def_rw("periodic_orbtial_cutoff", &PeriodicBox::PerioidicThreshold::periodic_orbtial_cutoff)
        .def_rw("periodic_charge_cutoff_real", &PeriodicBox::PerioidicThreshold::periodic_charge_cutoff_real)
        .def_rw("periodic_charge_cutoff_reciprocal", &PeriodicBox::PerioidicThreshold::periodic_charge_cutoff_reciprocal);

    nb::class_<PeriodicBox::PeriodicParameter>(m, "PeriodicParameter")
        .def(nb::init<double, double, double, PeriodicBox::LatticeInfo, PeriodicBox::PerioidicThreshold>(),
             nb::arg("omega"), nb::arg("min_primitive_exponent"), nb::arg("max_primitive_exponent"), nb::arg("lattice"), nb::arg("thresholds"))
        .def_rw("omega", &PeriodicBox::PeriodicParameter::omega)
        .def_rw("min_primitive_exponent", &PeriodicBox::PeriodicParameter::min_primitive_exponent)
        .def_rw("max_primitive_exponent", &PeriodicBox::PeriodicParameter::max_primitive_exponent)
        .def_rw("lattice", &PeriodicBox::PeriodicParameter::lattice)
        .def_rw("thresholds", &PeriodicBox::PeriodicParameter::thresholds);
}
