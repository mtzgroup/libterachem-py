#include <cibox/dcibox.h>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include "../util.hpp"
#include "cibox.hpp"

namespace py = pybind11;
using namespace py::literals;

void bind_cibox_types(py::module &m) {
    py::module cibox = m.def_submodule("cibox");
    
    py::class_<CiBox::ActiveSpaceInfo>(cibox, "ActiveSpaceInfo")
        .def(py::init<int, int, int, int>(),
             py::arg("num_active_orbitals"), py::arg("num_closed_orbitals"), py::arg("num_alpha_electrons"), py::arg("num_beta_electrons"))
        .def_readwrite("num_active_orbitals", &CiBox::ActiveSpaceInfo::NumActiveOrbitals)
        .def_readwrite("num_closed_orbitals", &CiBox::ActiveSpaceInfo::NumClosedOrbitals)
        .def_readwrite("num_alpha_electrons", &CiBox::ActiveSpaceInfo::NumAlphaElectrons)
        .def_readwrite("num_beta_electrons", &CiBox::ActiveSpaceInfo::NumBetaElectrons);

    py::class_<DavidsonOptions>(cibox, "DavidsonOptions")
        .def(py::init<>())
        .def_readwrite("num_states", &DavidsonOptions::NumStates)
        .def_readwrite("num_guess_vecs", &DavidsonOptions::NumGuessVecs)
        .def_readwrite("guess_vecs_per_root", &DavidsonOptions::GuessVecsPerRoot)
        .def_readwrite("num_vecs_to_store", &DavidsonOptions::NumVecsToStore)
        .def_readwrite("max_iter", &DavidsonOptions::MaxIter)
        .def_readwrite("max_subspace", &DavidsonOptions::MaxSubspace)
        .def_readwrite("collapse_vecs_per_root", &DavidsonOptions::CollapseVecsPerRoot)
        .def_readwrite("orthogonalization_rate", &DavidsonOptions::OrthogonalizationRate)
        .def_readwrite("ctol", &DavidsonOptions::CTol)
        .def_readwrite("stol", &DavidsonOptions::STol)
        .def_readwrite("user_guess", &DavidsonOptions::UserGuess)
        .def_readwrite("restart", &DavidsonOptions::Restart)
        .def_readwrite("print_info", &DavidsonOptions::PrintInfo)
        .def_readwrite("incremental", &DavidsonOptions::Incremental)
        .def_readwrite("no_orth", &DavidsonOptions::NoOrth)
        .def_readwrite("rrfci", &DavidsonOptions::RRFCI)
        .def_readwrite("timings", &DavidsonOptions::Timings)
        .def_readwrite("h00_block_size", &DavidsonOptions::H00BlockSize)
        .def_readwrite("sigma_method", &DavidsonOptions::SigmaMethod)
        .def_readwrite("sigma_precision", &DavidsonOptions::SigmaPrecision)
        .def_readwrite("spin_penalty", &DavidsonOptions::SpinPenalty)
        .def_readwrite("spin_penalty_value", &DavidsonOptions::SpinPenaltyValue)
        .def_readwrite("spin_project", &DavidsonOptions::SpinProject)
        .def_readwrite("spin_project_tol", &DavidsonOptions::SpinProjectTol)
        .def_readwrite("spin_project_method", &DavidsonOptions::SpinProjectMethod)
        .def_readwrite("follow_spin_expectation", &DavidsonOptions::FollowSpinExpectation)
        .def_readwrite("casscfr_restart", &DavidsonOptions::CASSCFRestart)
        .def_readwrite("max_product_terms", &DavidsonOptions::MaxProductTerms)
        .def_readwrite("preconditioner", &DavidsonOptions::preconditioner)
        .def_property(
            "guess_file",
            [](const DavidsonOptions &self) { return py::str(self.GuessFile); },
            [](DavidsonOptions &self, const char* val) { strcpy(self.GuessFile, val); }
        )
        .def_property(
            "restart_file",
            [](const DavidsonOptions &self) { return py::str(self.RestartFile); },
            [](DavidsonOptions &self, const char* val) { strcpy(self.RestartFile, val); }
        )
        .def("set_defaults", &DavidsonOptions::SetDefaults)
        .def("read_start_file", [](
            DavidsonOptions &self,
            std::vector<std::string> val,
            std::vector<std::string> name,
            int valid_rows,
            pycarray_t<int> key_used,
            const char* prefix
        ) {
            self.ReadStartFile(list_str(val), list_str(name), valid_rows, arri(key_used), prefix);
        }, "val"_a, "name"_a, "valid_rows"_a, "key_used"_a, "prefix"_a)
        .def("sanity_check", &DavidsonOptions::SanityCheck);

    py::class_<CiBox::CiBoxOptions>(cibox, "CIBoxOptions")
        .def(py::init<>())
        .def_readwrite("dav_opt", &CiBox::CiBoxOptions::DavOpt)
        .def_readwrite("solver", &CiBox::CiBoxOptions::Solver)
        .def_property(
            "target_states",
            [](const CiBox::CiBoxOptions &self) { return py::array_t<int>(CiBox::MAX_MULTIPLICITY, self.TargetStates); },
            [](CiBox::CiBoxOptions &self, pycarray_t<int> a) { arri(a).copy_to(self.TargetStates); }
        )
        .def_readwrite("num_singlets", &CiBox::CiBoxOptions::NumSinglets)
        .def_readwrite("num_doublets", &CiBox::CiBoxOptions::NumDoublets)
        .def_readwrite("num_triplets", &CiBox::CiBoxOptions::NumTriplets)
        .def_readwrite("num_quartets", &CiBox::CiBoxOptions::NumQuartets)
        .def_readwrite("num_quintets", &CiBox::CiBoxOptions::NumQuintets)
        .def_readwrite("num_sextets", &CiBox::CiBoxOptions::NumSextets)
        .def_readwrite("num_septets", &CiBox::CiBoxOptions::NumSeptets)
        .def_readwrite("num_core_singlets", &CiBox::CiBoxOptions::NumCoreSinglets)
        .def_readwrite("num_core_doublets", &CiBox::CiBoxOptions::NumCoreDoublets)
        .def_readwrite("num_core_triplets", &CiBox::CiBoxOptions::NumCoreTriplets)
        .def_readwrite("num_core_quartets", &CiBox::CiBoxOptions::NumCoreQuartets)
        .def_readwrite("num_core_quintets", &CiBox::CiBoxOptions::NumCoreQuintets)
        .def_readwrite("num_core_sextets", &CiBox::CiBoxOptions::NumCoreSextets)
        .def_readwrite("num_core_septets", &CiBox::CiBoxOptions::NumCoreSeptets)
        .def_readwrite("cas_core", &CiBox::CiBoxOptions::CASCore)
        .def_readwrite("core_e_thres", &CiBox::CiBoxOptions::CoreEThres)
        .def_readwrite("svd_thresh", &CiBox::CiBoxOptions::SvdThresh)
        .def_readwrite("num_states", &CiBox::CiBoxOptions::NumStates)
        .def_readwrite("grad_state", &CiBox::CiBoxOptions::GradState)
        .def_readwrite("grad_mult", &CiBox::CiBoxOptions::GradMult)
        .def_readwrite("grad_print", &CiBox::CiBoxOptions::GradPrint)
        .def_readwrite("num_alpha", &CiBox::CiBoxOptions::NumAlpha)
        .def_readwrite("num_beta", &CiBox::CiBoxOptions::NumBeta)
        .def_readwrite("csf_basis", &CiBox::CiBoxOptions::CSFBasis)
        .def_readwrite("sigma_timings", &CiBox::CiBoxOptions::SigmaTimings)
        .def_readwrite("rdm_timings", &CiBox::CiBoxOptions::RDMTimings)
        .def_readwrite("csf_timings", &CiBox::CiBoxOptions::CSFTimings)
        .def_readwrite("list_timings", &CiBox::CiBoxOptions::ListTimings)
        .def_readwrite("paged_gpu_det_thresh", &CiBox::CiBoxOptions::PagedGpuDetThresh)
        .def_readwrite("rdm_unit_test", &CiBox::CiBoxOptions::RDM_unit_test)
        .def_readwrite("restart", &CiBox::CiBoxOptions::Restart)
        .def_readwrite("restart_write_freq", &CiBox::CiBoxOptions::RestartWriteFreq)
        .def_property(
            "restart_file",
            [](const CiBox::CiBoxOptions &self) { return py::str(self.RestartFile); },
            [](CiBox::CiBoxOptions &self, const char* val) { strcpy(self.RestartFile, val); }
        )
        .def_readwrite("charges", &CiBox::CiBoxOptions::Charges)
        .def_readwrite("ntos", &CiBox::CiBoxOptions::NTOs)
        .def_readwrite("enue", &CiBox::CiBoxOptions::ENUE)
        .def_readwrite("matrop_nos", &CiBox::CiBoxOptions::MatropNOs)
        .def_readwrite("relaxed_dipoles", &CiBox::CiBoxOptions::RelaxedDipoles)
        .def_readwrite("dft", &CiBox::CiBoxOptions::DFT)
        .def_readwrite("dft_embedding", &CiBox::CiBoxOptions::DFTEmbedding)
        .def_readwrite("spin_orbit", &CiBox::CiBoxOptions::SpinOrbit)
        .def_readwrite("alpha_cas", &CiBox::CiBoxOptions::AlphaCAS)
        .def_readwrite("alpha_cas_val", &CiBox::CiBoxOptions::AlphaCASVal)
        .def_readwrite("save_vectors", &CiBox::CiBoxOptions::SaveVectors)
        .def_readwrite("write_vecs", &CiBox::CiBoxOptions::WriteVecs)
        .def_readwrite("overlaps", &CiBox::CiBoxOptions::Overlaps)
        .def("set_defaults", &CiBox::CiBoxOptions::SetDefaults)
        .def("read_start_file", [](
            CiBox::CiBoxOptions &self,
            std::vector<std::string> val,
            std::vector<std::string> name,
            int valid_rows,
            pycarray_t<int> key_used,
            const char* prefix
        ) {
            self.ReadStartFile(list_str(val), list_str(name), valid_rows, arri(key_used), prefix);
        }, "val"_a, "name"_a, "valid_rows"_a, "key_used"_a, "prefix"_a);

    py::class_<CiBox::CiSolveRequest>(cibox, "CiSolveRequest")
        .def(py::init<>())
        .def_property(
            "target_states",
            [](const CiBox::CiSolveRequest &self) { return py::array_t<int>(CiBox::MAX_MULTIPLICITY, self.TargetStates); },
            [](CiBox::CiSolveRequest &self, pycarray_t<int> a) { arri(a).copy_to(self.TargetStates); }
        )
        .def_property(
            "core_states",
            [](const CiBox::CiSolveRequest &self) { return py::array_t<int>(CiBox::MAX_MULTIPLICITY, self.CoreStates); },
            [](CiBox::CiSolveRequest &self, pycarray_t<int> a) { arri(a).copy_to(self.CoreStates); }
        )
        .def_readwrite("num_states", &CiBox::CiSolveRequest::NumStates)
        .def_readwrite("cas_core", &CiBox::CiSolveRequest::CASCore)
        .def_readwrite("core_e_thres", &CiBox::CiSolveRequest::CoreEThres)
        .def_readwrite("restart", &CiBox::CiSolveRequest::Restart)
        .def_property(
            "restart_file",
            [](const CiBox::CiSolveRequest &self) { return py::str(self.RestartFile); },
            [](CiBox::CiSolveRequest &self, const char* val) { strcpy(self.RestartFile, val); }
        )
        .def_static("from_options", &CiBox::CiSolveRequest::FromOptions, "opt"_a);
}