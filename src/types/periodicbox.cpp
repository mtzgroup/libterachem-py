#include <periodicbox/periodicbox.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "../util.hpp"
#include "periodicbox.hpp"

namespace py = pybind11;
using namespace py::literals;

void bind_periodicbox_types(py::module &pm) {
    py::module m = pm.def_submodule("periodicbox");

    py::class_<PeriodicBox::LatticeVector>(m, "LatticeVector")
        .def(py::init([](pycarray_t<double> real_space, pycarray_t<double> reciprocal_space) {
            PeriodicBox::LatticeVector r;
            arrd(real_space).copy_to(r.real_space);
            arrd(reciprocal_space).copy_to(r.reciprocal_space);
            return r;
        }), py::arg("real_space"), py::arg("reciprocal_space"))
        .def_property(
            "real_space",
            [](const PeriodicBox::LatticeVector &self) { return py::array_t<double>(9, self.real_space); },
            [](PeriodicBox::LatticeVector &self, pycarray_t<double> a) { arrd(a).copy_to(self.real_space); }
        )
        .def_property(
            "reciprocal_space",
            [](const PeriodicBox::LatticeVector &self) { return py::array_t<double>(9, self.reciprocal_space); },
            [](PeriodicBox::LatticeVector &self, pycarray_t<double> a) { arrd(a).copy_to(self.reciprocal_space); }
        );

    py::class_<PeriodicBox::LatticeInfo>(m, "LatticeInfo")
        .def(py::init<double, double, double, double, double, double, PeriodicBox::LatticeVector, double, double, int>(),
             py::arg("a"), py::arg("b"), py::arg("c"), py::arg("alpha"), py::arg("beta"), py::arg("gamma"), py::arg("unit_cell"), py::arg("V_real"), py::arg("K_min_norm"), py::arg("dimension"))
        .def_readwrite("a", &PeriodicBox::LatticeInfo::a)
        .def_readwrite("b", &PeriodicBox::LatticeInfo::b)
        .def_readwrite("c", &PeriodicBox::LatticeInfo::c)
        .def_readwrite("alpha", &PeriodicBox::LatticeInfo::alpha)
        .def_readwrite("beta", &PeriodicBox::LatticeInfo::beta)
        .def_readwrite("gamma", &PeriodicBox::LatticeInfo::gamma)
        .def_readwrite("unit_cell", &PeriodicBox::LatticeInfo::unit_cell)
        .def_readwrite("V_real", &PeriodicBox::LatticeInfo::V_real)
        .def_readwrite("K_min_norm", &PeriodicBox::LatticeInfo::K_min_norm)
        .def_readwrite("dimension", &PeriodicBox::LatticeInfo::dimension)
        .def("calculate_lattice_vector", &PeriodicBox::LatticeInfoMethods::calculate_lattice_vector)
        .def("set_trash_default", &PeriodicBox::LatticeInfoMethods::set_trash_default)
        .def("print", &PeriodicBox::LatticeInfoMethods::print);

    py::class_<PeriodicBox::PerioidicThreshold>(m, "PerioidicThreshold")
        .def(py::init<double, double, double>(),
             py::arg("periodic_orbtial_cutoff"), py::arg("periodic_charge_cutoff_real"), py::arg("periodic_charge_cutoff_reciprocal"))
        .def_readwrite("periodic_orbtial_cutoff", &PeriodicBox::PerioidicThreshold::periodic_orbtial_cutoff)
        .def_readwrite("periodic_charge_cutoff_real", &PeriodicBox::PerioidicThreshold::periodic_charge_cutoff_real)
        .def_readwrite("periodic_charge_cutoff_reciprocal", &PeriodicBox::PerioidicThreshold::periodic_charge_cutoff_reciprocal);

    py::class_<PeriodicBox::PeriodicParameter>(m, "PeriodicParameter")
        .def(py::init<double, double, double, PeriodicBox::LatticeInfo, PeriodicBox::PerioidicThreshold>(),
             py::arg("omega"), py::arg("min_primitive_exponent"), py::arg("max_primitive_exponent"), py::arg("lattice"), py::arg("thresholds"))
        .def_readwrite("omega", &PeriodicBox::PeriodicParameter::omega)
        .def_readwrite("min_primitive_exponent", &PeriodicBox::PeriodicParameter::min_primitive_exponent)
        .def_readwrite("max_primitive_exponent", &PeriodicBox::PeriodicParameter::max_primitive_exponent)
        .def_readwrite("lattice", &PeriodicBox::PeriodicParameter::lattice)
        .def_readwrite("thresholds", &PeriodicBox::PeriodicParameter::thresholds);
}
