#include <cibox/dcibox.h>
#include <nanobind/nanobind.h>

#include "../util.hpp"
#include "cibox.hpp"

namespace nb = nanobind;
using namespace nb::literals;

void bind_cibox_types(nb::module_ &m) {
    nb::module_ cibox = m.def_submodule("cibox");

    nb::class_<CiBox::ActiveSpaceInfo>(cibox, "ActiveSpaceInfo")
        .def(nb::init<int, int, int, int>(),
             nb::arg("num_active_orbitals"), nb::arg("num_closed_orbitals"), nb::arg("num_alpha_electrons"), nb::arg("num_beta_electrons"))
        .def_rw("num_active_orbitals", &CiBox::ActiveSpaceInfo::NumActiveOrbitals)
        .def_rw("num_closed_orbitals", &CiBox::ActiveSpaceInfo::NumClosedOrbitals)
        .def_rw("num_alpha_electrons", &CiBox::ActiveSpaceInfo::NumAlphaElectrons)
        .def_rw("num_beta_electrons", &CiBox::ActiveSpaceInfo::NumBetaElectrons);

    nb::class_<DavidsonOptions>(cibox, "DavidsonOptions")
        .def(nb::init<>())
        .def_rw("num_states", &DavidsonOptions::NumStates)
        .def_rw("num_guess_vecs", &DavidsonOptions::NumGuessVecs)
        .def_rw("guess_vecs_per_root", &DavidsonOptions::GuessVecsPerRoot)
        .def_rw("num_vecs_to_store", &DavidsonOptions::NumVecsToStore)
        .def_rw("max_iter", &DavidsonOptions::MaxIter)
        .def_rw("max_subspace", &DavidsonOptions::MaxSubspace)
        .def_rw("collapse_vecs_per_root", &DavidsonOptions::CollapseVecsPerRoot)
        .def_rw("orthogonalization_rate", &DavidsonOptions::OrthogonalizationRate)
        .def_rw("ctol", &DavidsonOptions::CTol)
        .def_rw("stol", &DavidsonOptions::STol)
        .def_rw("user_guess", &DavidsonOptions::UserGuess)
        .def_rw("restart", &DavidsonOptions::Restart)
        .def_rw("print_info", &DavidsonOptions::PrintInfo)
        .def_rw("incremental", &DavidsonOptions::Incremental)
        .def_rw("no_orth", &DavidsonOptions::NoOrth)
        .def_rw("rrfci", &DavidsonOptions::RRFCI)
        .def_rw("timings", &DavidsonOptions::Timings)
        .def_rw("h00_block_size", &DavidsonOptions::H00BlockSize)
        .def_rw("sigma_method", &DavidsonOptions::SigmaMethod)
        .def_rw("sigma_precision", &DavidsonOptions::SigmaPrecision)
        .def_rw("spin_penalty", &DavidsonOptions::SpinPenalty)
        .def_rw("spin_penalty_value", &DavidsonOptions::SpinPenaltyValue)
        .def_rw("spin_project", &DavidsonOptions::SpinProject)
        .def_rw("spin_project_tol", &DavidsonOptions::SpinProjectTol)
        .def_rw("spin_project_method", &DavidsonOptions::SpinProjectMethod)
        .def_rw("follow_spin_expectation", &DavidsonOptions::FollowSpinExpectation)
        .def_rw("casscfr_restart", &DavidsonOptions::CASSCFRestart)
        .def_rw("max_product_terms", &DavidsonOptions::MaxProductTerms)
        .def_rw("preconditioner", &DavidsonOptions::preconditioner)
        .def_prop_rw(
            "guess_file",
            [](const DavidsonOptions &self) { return nb::str(self.GuessFile); },
            [](DavidsonOptions &self, const char* val) { strcpy(self.GuessFile, val); }
        )
        .def_prop_rw(
            "restart_file",
            [](const DavidsonOptions &self) { return nb::str(self.RestartFile); },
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

    nb::class_<CiBox::CiBoxOptions>(cibox, "CIBoxOptions")
        .def(nb::init<>())
        .def_rw("dav_opt", &CiBox::CiBoxOptions::DavOpt)
        .def_rw("solver", &CiBox::CiBoxOptions::Solver)
        .def_prop_rw(
            "target_states",
            [](const CiBox::CiBoxOptions &self) { return as_ndarray(self.TargetStates, CiBox::MAX_MULTIPLICITY); },
            [](CiBox::CiBoxOptions &self, pycarray_t<int> a) { arri(a).copy_to(self.TargetStates); }
        )
        .def_rw("num_singlets", &CiBox::CiBoxOptions::NumSinglets)
        .def_rw("num_doublets", &CiBox::CiBoxOptions::NumDoublets)
        .def_rw("num_triplets", &CiBox::CiBoxOptions::NumTriplets)
        .def_rw("num_quartets", &CiBox::CiBoxOptions::NumQuartets)
        .def_rw("num_quintets", &CiBox::CiBoxOptions::NumQuintets)
        .def_rw("num_sextets", &CiBox::CiBoxOptions::NumSextets)
        .def_rw("num_septets", &CiBox::CiBoxOptions::NumSeptets)
        .def_rw("num_core_singlets", &CiBox::CiBoxOptions::NumCoreSinglets)
        .def_rw("num_core_doublets", &CiBox::CiBoxOptions::NumCoreDoublets)
        .def_rw("num_core_triplets", &CiBox::CiBoxOptions::NumCoreTriplets)
        .def_rw("num_core_quartets", &CiBox::CiBoxOptions::NumCoreQuartets)
        .def_rw("num_core_quintets", &CiBox::CiBoxOptions::NumCoreQuintets)
        .def_rw("num_core_sextets", &CiBox::CiBoxOptions::NumCoreSextets)
        .def_rw("num_core_septets", &CiBox::CiBoxOptions::NumCoreSeptets)
        .def_rw("cas_core", &CiBox::CiBoxOptions::CASCore)
        .def_rw("core_e_thres", &CiBox::CiBoxOptions::CoreEThres)
        .def_rw("svd_thresh", &CiBox::CiBoxOptions::SvdThresh)
        .def_rw("num_states", &CiBox::CiBoxOptions::NumStates)
        .def_rw("grad_state", &CiBox::CiBoxOptions::GradState)
        .def_rw("grad_mult", &CiBox::CiBoxOptions::GradMult)
        .def_rw("grad_print", &CiBox::CiBoxOptions::GradPrint)
        .def_rw("num_alpha", &CiBox::CiBoxOptions::NumAlpha)
        .def_rw("num_beta", &CiBox::CiBoxOptions::NumBeta)
        .def_rw("csf_basis", &CiBox::CiBoxOptions::CSFBasis)
        .def_rw("sigma_timings", &CiBox::CiBoxOptions::SigmaTimings)
        .def_rw("rdm_timings", &CiBox::CiBoxOptions::RDMTimings)
        .def_rw("csf_timings", &CiBox::CiBoxOptions::CSFTimings)
        .def_rw("list_timings", &CiBox::CiBoxOptions::ListTimings)
        .def_rw("paged_gpu_det_thresh", &CiBox::CiBoxOptions::PagedGpuDetThresh)
        .def_rw("rdm_unit_test", &CiBox::CiBoxOptions::RDM_unit_test)
        .def_rw("restart", &CiBox::CiBoxOptions::Restart)
        .def_rw("restart_write_freq", &CiBox::CiBoxOptions::RestartWriteFreq)
        .def_prop_rw(
            "restart_file",
            [](const CiBox::CiBoxOptions &self) { return nb::str(self.RestartFile); },
            [](CiBox::CiBoxOptions &self, const char* val) { strcpy(self.RestartFile, val); }
        )
        .def_rw("charges", &CiBox::CiBoxOptions::Charges)
        .def_rw("ntos", &CiBox::CiBoxOptions::NTOs)
        .def_rw("enue", &CiBox::CiBoxOptions::ENUE)
        .def_rw("matrop_nos", &CiBox::CiBoxOptions::MatropNOs)
        .def_rw("relaxed_dipoles", &CiBox::CiBoxOptions::RelaxedDipoles)
        .def_rw("dft", &CiBox::CiBoxOptions::DFT)
        .def_rw("dft_embedding", &CiBox::CiBoxOptions::DFTEmbedding)
        .def_rw("spin_orbit", &CiBox::CiBoxOptions::SpinOrbit)
        .def_rw("alpha_cas", &CiBox::CiBoxOptions::AlphaCAS)
        .def_rw("alpha_cas_val", &CiBox::CiBoxOptions::AlphaCASVal)
        .def_rw("save_vectors", &CiBox::CiBoxOptions::SaveVectors)
        .def_rw("write_vecs", &CiBox::CiBoxOptions::WriteVecs)
        .def_rw("overlaps", &CiBox::CiBoxOptions::Overlaps)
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

    nb::class_<CiBox::CiSolveRequest>(cibox, "CiSolveRequest")
        .def(nb::init<>())
        .def_prop_rw(
            "target_states",
            [](const CiBox::CiSolveRequest &self) { return as_ndarray(self.TargetStates, CiBox::MAX_MULTIPLICITY); },
            [](CiBox::CiSolveRequest &self, pycarray_t<int> a) { arri(a).copy_to(self.TargetStates); }
        )
        .def_prop_rw(
            "core_states",
            [](const CiBox::CiSolveRequest &self) { return as_ndarray(self.CoreStates, CiBox::MAX_MULTIPLICITY); },
            [](CiBox::CiSolveRequest &self, pycarray_t<int> a) { arri(a).copy_to(self.CoreStates); }
        )
        .def_rw("num_states", &CiBox::CiSolveRequest::NumStates)
        .def_rw("cas_core", &CiBox::CiSolveRequest::CASCore)
        .def_rw("core_e_thres", &CiBox::CiSolveRequest::CoreEThres)
        .def_rw("restart", &CiBox::CiSolveRequest::Restart)
        .def_prop_rw(
            "restart_file",
            [](const CiBox::CiSolveRequest &self) { return nb::str(self.RestartFile); },
            [](CiBox::CiSolveRequest &self, const char* val) { strcpy(self.RestartFile, val); }
        )
        .def_static("from_options", &CiBox::CiSolveRequest::FromOptions, "opt"_a);
}
