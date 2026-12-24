#ifdef _OPENMP
#include <omp.h>
#endif
#include <string>
#include <vector>
#include <numeric>
#include <algorithm>
#include <iostream>
#include <fstream>
#include <stdio.h>
#include <cmath>
#include <stdexcept>
#include <array>
#include <random>
#include <map>

#include <spdlog/spdlog.h>
#include <spdlog/sinks/basic_file_sink.h>
#include <spdlog/cfg/env.h>

#include <boost/algorithm/string.hpp>

// Python Binding
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <optional>
#include <pybind11/numpy.h>
namespace py = pybind11;

#include "cosmolike/basics.h"
#include "cosmolike/bias.h"
#include "cosmolike/baryons.h"
#include "cosmolike/cosmo2D.h"
#include "cosmolike/cosmo3D.h"
#include "cosmolike/halo_model/halo.h"
#include "cosmolike/radial_weights.h"
#include "cosmolike/pt_cfastpt.h"
#include "cosmolike/redshift_spline.h"
#include "cosmolike/structs.h"

extern "C" {
#include "log.c/src/log.h"
}

#include <carma.h>
#include <armadillo>
#include "cosmolike/generic_interface.hpp"
#include "cosmolike/pt_cfastpt_wrapper.hpp"
#include "cosmolike/halo_model/halo_ia_wrapper.hpp"
#include "cosmolike/cosmo3D_wrapper.hpp"
#ifndef COSMOLIKE_NO_COVARIANCE
#include "cosmolike/covariances/spectra_interface_cov.hpp"
#include "cosmolike/covariances/cluster_interface_cov.hpp"
#endif
#include "cosmolike/cosmo2D_wrapper.hpp"
#include "cosmolike/cosmo2D_scuts_wrapper.hpp"
#include "cosmolike/halo_model/halo_wrapper.hpp"
#include "cosmolike/cluster_data_vector/generic_interface_cluster.hpp"
#include "cosmolike/cluster_data_vector/halo_cluster.h"
#include "cosmolike/cluster_data_vector/redshift_spline_cluster.h"
#include "cosmolike/cluster_data_vector/cosmo2D_wrapper_cluster.hpp"
#include "cosmolike/cluster_data_vector/halo_wrapper_cluster.hpp"

PYBIND11_MODULE(cosmolike_des_cluster_interface, m)
{
  cosmolike_interface::bind_pt_cfastpt(m);
  cosmolike_interface::set_blas_single_threaded();
#ifndef COSMOLIKE_NO_COVARIANCE
  cosmolike_interface::bind_covariance(m);
  cosmolike_interface::bind_covariance_cluster(m);
  m.attr("has_covariance") = true;
#else
  m.attr("has_covariance") = false;
#endif
  m.doc() = "CosmoLike Interface for the DES cluster (4x2pt + N) Module";

  // --------------------------------------------------------------------
  // INIT FUNCTIONS
  // --------------------------------------------------------------------
  m.def("init_ntable_lmax",
      &cosmolike_interface::init_ntable_lmax,
      "Set the maximum multipole of the real-space projection tables",
      (py::arg("lmax") = 75000).none(false)
    );

  m.def("init_ntable_ell_internal",
      &cosmolike_interface::init_ntable_ell_internal,
      "Coarse exact-quadrature ell nodes of the C_ss/C_gs/C_gk/C_ks "
      "tables and of the scale-cut tables' ell axis, cubic-spline "
      "upsampled to N_ell; 0 = exact per-node quadrature",
      (py::arg("nell_internal") = 192).none(false)
    );

  m.def("init_ntable_dcx_dlnk_nlnk_internal",
      &cosmolike_interface::init_ntable_dcx_dlnk_nlnk_internal,
      "Coarse exact ln k nodes of the scale-cut machinery (the dC "
      "tables and the dlnxi/dlnw caches), cubic upsampled; the ell "
      "axis follows N_ell_internal; default 128 of the 256 grid, "
      "0 = exact",
      (py::arg("nlnk_internal") = 128).none(false)
    );

  m.def("init_ntable_halo_ia_lmax",
      &cosmolike_interface::init_ntable_halo_ia_lmax,
      "Highest multipole of the halo-model IA satellite profile: 2, 4 "
      "or 6 (Fortuna et al. 2021: 6)",
      (py::arg("halo_ia_lmax") = 6).none(false)
    );

  m.def("sigma2",
      &sigma2_field,
      "Mass variance sigma^2(M,a) from FFTLog; M in M_sun/h, "
      "field 0 = total matter, 1 = cold dark matter + baryons",
      (py::arg("M")).none(false),
      py::arg("a") = 1.0,
      py::arg("field") = 0
    );

  // accuracy_boost scales the interpolation tables. The magnitude of
  // integration_accuracy selects the quadrature level. Each factor
  // multiplies the node count for one probe and defaults to one.
  // ss measures shear, gs galaxy-galaxy lensing and gg clustering.
  // cg, cc and cs control cluster correlations and n controls counts.
  m.def("init_accuracy_boost",
      [](double accuracy_boost, int integration_accuracy,
         double integration_accuracy_ss, double integration_accuracy_gs,
         double integration_accuracy_gg,
         double integration_accuracy_cg, double integration_accuracy_cc,
         double integration_accuracy_cs, double integration_accuracy_n,
         std::optional<double> internal_accuracyboost) {
        cosmolike_interface::validate_accuracy_boost(
          accuracy_boost, integration_accuracy);
        cosmolike_interface::apply_cosmo2D_accuracy_boost(
          accuracy_boost, integration_accuracy, integration_accuracy_ss,
          integration_accuracy_gs, integration_accuracy_gg);
        cosmolike_interface::apply_redshift_spline_accuracy_boost(
          accuracy_boost);
        cosmolike_interface::apply_nonlimber_accuracy_boost(
          accuracy_boost);
        cosmolike_interface::apply_halo_accuracy_boost(accuracy_boost);
        cosmolike_interface::apply_cosmo3D_accuracy_boost(
          accuracy_boost);
        cosmolike_interface::apply_pt_cfastpt_accuracy_boost(
          accuracy_boost, internal_accuracyboost);
        cosmolike_interface::apply_cluster_accuracy_boost(
          integration_accuracy_cg, integration_accuracy_cc,
          integration_accuracy_cs, integration_accuracy_n);
        Ntable.random = cosmolike_interface::RandomNumber::get_instance().get();
        spdlog::debug("{}: {}", "init_accuracy_boost",
                  cosmolike_interface::errends);
      },
      "accuracy_boost scales the tables; integration_accuracy selects the "
      "quadrature level; integration_accuracy_<probe> multiplies the nodes "
      "of one probe. internal_accuracyboost replaces, for this call only, "
      "the stored C FAST-PT ratio of convolution grid to output grid. "
      "Larger values are slower",
      (py::arg("accuracy_boost") = 1.0).none(false),
      (py::arg("integration_accuracy") = 0).none(false),
      (py::arg("integration_accuracy_ss") = 1.0).none(false),
      (py::arg("integration_accuracy_gs") = 1.0).none(false),
      (py::arg("integration_accuracy_gg") = 1.0).none(false),
      (py::arg("integration_accuracy_cg") = 1.0).none(false),
      (py::arg("integration_accuracy_cc") = 1.0).none(false),
      (py::arg("integration_accuracy_cs") = 1.0).none(false),
      (py::arg("integration_accuracy_n") = 1.0).none(false),
      py::kw_only(), py::arg("internal_accuracyboost") = py::none()
    );

  m.def("get_shear_quadrature_nodes", &get_shear_quadrature_nodes,
      "Last resolved shear order in this model, or zero if unavailable.");

  m.def("init_accuracy_boost_cluster",
      &cosmolike_interface::init_accuracy_boost_cluster,
      "Set cluster quadrature factors and refresh cluster caches",
      (py::arg("integration_accuracy_cg") = 1.0).none(false),
      (py::arg("integration_accuracy_cc") = 1.0).none(false),
      (py::arg("integration_accuracy_cs") = 1.0).none(false),
      (py::arg("integration_accuracy_n") = 1.0).none(false)
    );

  m.def("init_photoz_histogram_akima",
      &cosmolike_interface::init_photoz_histogram_akima,
      "Select n(z): 0 original midpoint curve, 1 histogram + Akima",
      (py::arg("enabled") = 0).none(false),
      (py::arg("preparation_factor") = 3).none(false)
    );

  m.def("init_photoz_conventions",
      &cosmolike_interface::init_photoz_conventions,
      "Set the n(z) interpolation type (0: cspline, 1: linear, 2+: steffen) "
      "and the n(z) file z-column convention (0: Z_LOW, 1: Z_MID)",
      (py::arg("interpolation_type") = 0).none(false),
      (py::arg("zmid_convention") = 0).none(false)
    );

  m.def("init_fpt_internal_boost",
      &cosmolike_interface::init_fpt_internal_boost,
      "Set the C-FAST-PT internal (convolution) grid as a fraction of the "
      "output table (1.0 = grids equal, the exact legacy path)",
      (py::arg("internal_boost") = 1.0).none(false)
    );

  m.def("init_nonlimber_accuracy_boost",
      &cosmolike_interface::init_nonlimber_accuracy_boost,
      "Refine the non-Limber FFTLog chi grid (Ntable.NL_Nchi) on top of the "
      "accuracy boost (1.0 = the accuracy boost alone)",
      (py::arg("nonlimber_boost") = 1.0).none(false)
    );

  m.def("init_lensing_efficiency_refinement",
      &cosmolike_interface::init_lensing_efficiency_refinement,
      "Multiply the intervals of the lensing-efficiency scale-factor grid "
      "(Ntable.N_a) on top of the accuracy boost (integer 1-16; 1 = the "
      "accuracy boost alone)",
      (py::arg("refinement") = 1).none(false)
    );

  m.def("init_fastpt_refinement",
      &cosmolike_interface::init_fastpt_refinement,
      "Multiply the intervals of the C-FAST-PT output k grid on top of the "
      "accuracy boost (integer 1-16; 1 = the accuracy boost alone)",
      (py::arg("refinement") = 1).none(false)
    );

  m.def("get_lensing_efficiency_nodes",
      []() { return Ntable.N_a; },
      "Return Ntable.N_a, the lensing-efficiency scale-factor grid size"
    );

  m.def("get_fastpt_nodes",
      &cosmolike_interface::get_fastpt_nodes,
      "Return the C-FAST-PT output k grid size of the next table build"
    );

  m.def("init_nonlimber_zmax",
      &cosmolike_interface::init_nonlimber_zmax,
      "Upper redshift of the galaxy and cluster non-Limber FFTLog grids; "
      "finite and >= 4.0. Changes invalidate the cached projections.",
      (py::arg("zmax") = 4.0).none(false)
    );

  m.def("get_nonlimber_zmax",
      []() { return Ntable.NL_zmax; },
      "Configured upper redshift of the non-Limber FFTLog grids"
    );

  m.def("init_adopt_limber_gs",
      &cosmolike_interface::init_adopt_limber_gs,
      "Galaxy-galaxy lensing: 1 = Limber at every multipole (default), "
      "0 = non-Limber below Ntable.LMAX_NOLIMBER",
      (py::arg("adopt_limber_gs") = 1).none(false)
    );

  m.def("init_adopt_limber_ss",
      &cosmolike_interface::init_adopt_limber_ss,
      "Cosmic shear: 1 = Limber at every multipole (default); "
      "0 = FKEM below Ntable.LMAX_NOLIMBER",
      (py::arg("adopt_limber_ss") = 1).none(false)
    );

  m.def("init_adopt_limber_gg",
      &cosmolike_interface::init_adopt_limber_gg,
      "Galaxy clustering: 0 = non-Limber below Ntable.LMAX_NOLIMBER, "
      "1 = Limber at every multipole",
      (py::arg("adopt_limber_gg") = 0).none(false)
    );

  m.def("init_lmax_nonlimber",
      &cosmolike_interface::init_lmax_nonlimber,
      "Multipole cap of the FKEM non-Limber paths (Ntable.LMAX_NOLIMBER; "
      "default 150): below it FKEM, above it Limber",
      py::arg("lmax").none(false)
    );

  m.def("init_nonlimber_tolerance",
      &cosmolike_interface::init_nonlimber_tolerance,
      "Early-exit tolerances of the non-Limber real-space C_l (gg_tol: "
      "w(theta), w_cc and w_cg, default 0.002; gs_tol: gamma_t, default "
      "0.01): a bin or pair switches to Limber once |C_l/C_l^Limber - 1| "
      "< tol; 0 = no early exit. Above accuracy boost 1, w(theta) and "
      "gamma_t use tol/(1 + 2 (boost - 1)); w_cc and w_cg always use "
      "gg_tol as given",
      (py::arg("gg_tol") = 0.002).none(false),
      (py::arg("gs_tol") = 0.01).none(false)
    );

  m.def("get_nonlimber_tolerance",
      &cosmolike_interface::get_nonlimber_tolerance,
      "The (gg, gs) early-exit tolerances that w(theta) and gamma_t use "
      "now: the init_nonlimber_tolerance settings, divided by "
      "1 + 2 (accuracy boost - 1) above accuracy boost 1. w_cc and w_cg "
      "use the gg setting undivided"
    );

  m.def("init_nonlimber_tolerance_ss",
      &cosmolike_interface::init_nonlimber_tolerance_ss,
      "Real-space FKEM shear early-exit tolerance; 0 disables early exit",
      (py::arg("ss_tol") = 0.0).none(false)
    );

  m.def("get_nonlimber_tolerance_ss",
      &cosmolike_interface::get_nonlimber_tolerance_ss,
      "Current boosted real-space FKEM shear early-exit tolerance"
    );

  m.def("init_include_HOD_GX",
      &cosmolike_interface::init_include_HOD_GX,
      "Galaxy probes: 0 = perturbative galaxy bias (default), 1 = "
      "halo-model (HOD) galaxy power from halo.c (needs "
      "adopt_limber_gg = 1, adopt_limber_gs = 1 and set_nuisance_hod)",
      (py::arg("include_HOD_GX") = 0).none(false)
    );

  m.def("init_include_halo_IA",
      &cosmolike_interface::init_include_halo_IA,
      "Cosmic shear and ggl: 0 = the init_IA model (default), 1 = "
      "halo-model IA (Fortuna et al. 2021; NLA, Limber gs, no HOD; "
      "needs set_nuisance_ia_halo)",
      (py::arg("include_halo_IA") = 0).none(false)
    );


  m.def("init_lowrank_nonlimber_gg",
      &cosmolike_interface::init_lowrank_nonlimber_gg,
      "Non-Limber galaxy clustering: flag 0 = FKEM (default), 1 = the "
      "low-rank DD engine (per-bin SVD of sqrt(P_g), nrank kept ranks, "
      "its own ell cap lmax; needs include_HOD_GX = 0)",
      (py::arg("flag") = 0).none(false),
      (py::arg("nrank") = 5).none(false),
      (py::arg("lmax") = 150).none(false)
    );


  m.def("init_baryons_contamination",
      py::overload_cast<std::string, std::string>(
         &cosmolike_interface::init_baryons_contamination),
      "Init data vector contamination (on the matter power spectrum) "
      "with baryons",
      py::arg("sim").none(false),
      py::arg("allsims").none(false)
    );

  m.def("init_bias", 
      &cosmolike_interface::init_bias, 
      "Set the bias modeling choices",
      py::arg("bias_model").none(false),
      py::return_value_policy::move
    );

  m.def("init_binning",
      &cosmolike_interface::init_binning_real_space,
      "Init Bining related variables",
      py::arg("ntheta_bins").none(false).noconvert(),
      py::arg("theta_min_arcmin").none(false),
      py::arg("theta_max_arcmin").none(false)
    );

  // The third argument has always set the common upper multipole.
  // Retain the earlier keyword for existing Python calls. Both spellings
  // leave the separate shear limit unset.
  const auto init_binning_fourier_without_shear =
      [](int nells, int lmin, int lmax) {
        cosmolike_interface::init_binning_fourier(nells, lmin, lmax, -1);
      };
  m.def("init_binning_fourier",
      init_binning_fourier_without_shear,
      "Set the common multipole range of the Fourier bins.",
      py::arg("nells").none(false).noconvert(),
      py::arg("lmin").none(false),
      py::arg("lmax").none(false)
    );
  m.def("init_binning_fourier",
      init_binning_fourier_without_shear,
      "The same call with the keyword lmax_shear, which here is the common "
      "upper multipole of the Fourier bins. No separate shear limit is set.",
      py::arg("nells").none(false).noconvert(),
      py::arg("lmin").none(false),
      py::arg("lmax_shear").none(false)
    );

  m.def("init_cosmo_runmode",
      &cosmolike_interface::init_cosmo_runmode,
      "Init Run Mode (should we force the matter power spectrum to be linear)",
      py::arg("is_linear").none(false)
    );

  m.def("init_data_real",
      [](std::string cov, std::string mask, std::string data) {
        using namespace cosmolike_interface;
        IP::get_instance().set(layout_3x2pt(Space::real), mask, data, cov);
      },
      "Load covariance matrix, mask (vec of 0/1s) and data vector",
      py::arg("COV").none(false),
      py::arg("MASK").none(false),
      py::arg("DATA").none(false)
    );

  m.def("init_IA",
      &cosmolike_interface::init_IA_fastpt,
      "Init IA related options",
      py::arg("ia_model").none(false).noconvert(),
      py::arg("ia_redshift_evolution").none(false).noconvert(),
      py::arg("ia_code").none(false).noconvert()
    );

  m.def("init_probes",
      &cosmolike_interface::init_probes,
      "Init Probes (cosmic shear or 2x2pt or 3x2pt...)",
      py::arg("possible_probes").none(false)
    );

  m.def("initial_setup",
      []() {
        cosmolike_interface::initial_setup();
        cosmolike_interface::reset_cluster();
      },
      "Initialize the galaxy and cluster state to its defaults"
    );

  m.def("init_redshift_distributions_from_files",
      &cosmolike_interface::init_redshift_distributions_from_files,
      "Init lens and source n(z) from files",
      py::arg("lens_multihisto_file").none(false),
      py::arg("lens_ntomo").none(false).noconvert(),
      py::arg("source_multihisto_file").none(false),
      py::arg("source_ntomo").none(false).noconvert()
    );

  m.def("init_survey_parameters",
      &cosmolike_interface::init_survey,
      "Init Survey Parameters",
      py::arg("surveyname").none(false),
      py::arg("area").none(false),
      py::arg("sigma_e").none(false)
    );

  m.def("read_redshift_distributions",
    &cosmolike_interface::read_redshift_distributions_from_files,
    "Read the lens and source n(z) files. Returns (lens, source); with "
    "lens_ntomo = 0 no lens file is read and lens is empty",
    py::arg("lens_multihisto_file").none(false),
    py::arg("lens_ntomo").none(false).noconvert(),
    py::arg("source_multihisto_file").none(false),
    py::arg("source_ntomo").none(false).noconvert(),
    py::return_value_policy::move
  );
  
  m.def("set_IA_PS",
      &cosmolike_interface::set_IA_PS,
      "Install the Python FAST-PT table of IA (IA_code = 1): PS = 12 rows "
      "of N values; kmin, kmax and cutoff in h/Mpc, with kmax one grid "
      "step above the last k",
      py::arg("PS").none(false),
      py::arg("kmin").none(false),
      py::arg("kmax").none(false),
      py::arg("cutoff").none(false),
      py::arg("N").none(false)
    );

  m.def("set_bias_PS",
      &cosmolike_interface::set_bias_PS,
      "Install the Python FAST-PT table of galaxy bias (IA_code = 1): PS = "
      "8 rows of N values; kmin, kmax and cutoff in h/Mpc, with kmax one "
      "grid step above the last k; sigma4 in (Mpc/h)^3",
      py::arg("PS").none(false),
      py::arg("kmin").none(false),
      py::arg("kmax").none(false),
      py::arg("cutoff").none(false),
      py::arg("sigma4").none(false),
      py::arg("N").none(false)
    );

  m.def("init_lens_sample_size",
      &cosmolike_interface::set_lens_sample_size,
      "Set the lens number of tomo bins",
      py::arg("Ntomo").none(false).noconvert()
    );

  m.def("init_source_sample_size",
      &cosmolike_interface::set_source_sample_size,
      "Set the source number of tomo bins",
      py::arg("Ntomo").none(false).noconvert()
    );

  m.def("init_ntomo_powerspectra",
    &cosmolike_interface::init_ntomo_powerspectra,
    "Set the number of power spectra"
  );

  // --------------------------------------------------------------------
  // SET FUNCTIONS
  // --------------------------------------------------------------------
  m.def("set_omp_threads",
    [](int n) {
#ifdef _OPENMP
      if (n > 0) { omp_set_num_threads(n); }
#else
      (void) n;
#endif
      cosmolike_interface::set_blas_single_threaded();
    },
    pybind11::arg("n"),
    "Set the OpenMP thread count for cosmolike's internal parallel regions. "
    "Call before computing because some "
    "Python libraries reset the OpenMP thread count to one");

  m.def("set_distances",
      [](const cosmolike_interface::CosmologyArray& z,
         const cosmolike_interface::CosmologyArray& chi)
      {
        spdlog::debug("\x1b[90m{}\x1b[0m: Begins", "set_distances");
        using namespace cosmolike_interface;
        set_distances(cosmology_column(z, "z"), cosmology_column(chi, "chi"));
        spdlog::debug("\x1b[90m{}\x1b[0m: Ends", "set_distances");
      },
      "Set Distance (Cosmology)",
       py::arg("z").none(false),
       py::arg("chi").none(false),
       py::return_value_policy::move
    );

  m.def("set_cosmology",
      [](const double omega_matter,
         const double hubble,
         const cosmolike_interface::CosmologyArray& io_log10k_2D,
         const cosmolike_interface::CosmologyArray& io_z_2D,
         const cosmolike_interface::CosmologyArray& io_lnP_linear,
         const cosmolike_interface::CosmologyArray& io_lnP_nonlinear,
         const cosmolike_interface::CosmologyArray& io_G,
         const cosmolike_interface::CosmologyArray& io_z_1D,
         const cosmolike_interface::CosmologyArray& io_chi,
         const double omega_baryon,
         const cosmolike_interface::CosmologyArray& io_z_G,
         const double omega_nu_h2,
         const cosmolike_interface::CosmologyArray& io_lnP_linear_cb)
      {
        spdlog::debug("\x1b[90m{}\x1b[0m: Begins", "set_cosmology");
        using namespace cosmolike_interface;
        // Validate every view before changing any cosmological state.
        const std::span<const double> logk =
            cosmology_column(io_log10k_2D, "log10k_2D");
        const std::span<const double> z_power =
            cosmology_column(io_z_2D, "z_2D");
        const std::span<const double> linear =
            cosmology_column(io_lnP_linear, "lnP_linear");
        const std::span<const double> cb =
            cosmology_column(io_lnP_linear_cb, "lnP_linear_cb");
        const std::span<const double> nonlinear =
            cosmology_column(io_lnP_nonlinear, "lnP_nonlinear");
        const std::span<const double> growth = cosmology_column(io_G, "G");
        const std::span<const double> z_growth =
            cosmology_column(io_z_G, "z_G");
        const std::span<const double> z_distance =
            cosmology_column(io_z_1D, "z_1D");
        const std::span<const double> distance =
            cosmology_column(io_chi, "chi");

        set_cosmological_parameters(omega_matter, omega_baryon, hubble,
                                    omega_nu_h2);
        set_linear_power_spectrum(logk, z_power, linear);
        // An omitted cold-matter + baryon table clears the previous one.
        set_linear_power_spectrum_cb(logk, z_power, cb);
        set_non_linear_power_spectrum(logk, z_power, nonlinear);
        // G can have a denser redshift grid than CAMB's transfer tables.
        set_growth(z_growth.empty() ? z_power : z_growth, growth);
        set_distances(z_distance, distance);
        spdlog::debug("\x1b[90m{}\x1b[0m: Ends", "set_cosmology");
      },
      "Set the cosmology. H0 in km/s/Mpc; log10k_2D = log10 of k in h/Mpc; "
      "lnP = ln of P in (Mpc/h)^3, with z as the fastest index; "
      "G = D(z) (1 + z); chi in Mpc/h; omegan2 = Omega_nu h^2; "
      "lnP_linear_cb = the linear power of cold dark matter + baryons",
       py::arg("omegam").none(false),
       py::arg("H0").none(false),
       py::arg("log10k_2D").none(false),
       py::arg("z_2D").none(false),
       py::arg("lnP_linear").none(false),
       py::arg("lnP_nonlinear").none(false),
       py::arg("G").none(false),
       py::arg("z_1D").none(false),
       py::arg("chi").none(false),
       (py::arg("omegab") = 0.0).none(false),
       (py::arg("z_G") = cosmolike_interface::CosmologyArray(0)).none(false),
       // Omega_nu h^2 of the massive neutrinos (CAMB's omnuh2)
       (py::arg("omegan2") = 0.0).none(false),
       // ln P_cb [(Mpc/h)^3], flattened as lnP_linear; empty = none
       (py::arg("lnP_linear_cb") =
         cosmolike_interface::CosmologyArray(0)).none(false),
       py::return_value_policy::move
    );

  m.def("set_baryon_pcs",
      [](arma::Mat<double> eigenvectors) {
        spdlog::debug("\x1b[90m{}\x1b[0m: Begins", "set_baryon_pcs");
        cosmolike_interface::BaryonScenario::get_instance()
          .set_pcs(eigenvectors);
        spdlog::debug("\x1b[90m{}\x1b[0m: Ends", "set_baryon_pcs");
      },
      "Load baryonic principal components from numpy array",
       py::arg("eigenvectors").none(false)
    );

  m.def("set_nuisance_ia",
      &cosmolike_interface::set_nuisance_IA,
      "Set nuisance Intrinsic Alignment (IA) amplitudes",
      py::arg("A1").none(false),
      py::arg("A2").none(false),
      py::arg("B_TA").none(false),
      py::return_value_policy::move
    );

  m.def("set_nuisance_bias",
      &cosmolike_interface::set_nuisance_bias_fastpt,
      "Set the galaxy bias per lens bin: B1, B2, B_MAG and B3nl are "
      "dimensionless, BK is in (c/H0)^2",
      py::arg("B1").none(false),
      py::arg("B2").none(false),
      py::arg("B_MAG").none(false),
      py::arg("B3nl").none(false),
      py::arg("BK").none(false),
      py::return_value_policy::move
    );

  m.def("set_nuisance_shear_calib",
      &cosmolike_interface::set_nuisance_shear_calib,
      "Set nuisance shear calibration amplitudes",
      py::arg("M").none(false),
      py::return_value_policy::move
    );

  m.def("set_nuisance_shear_photoz",
      &cosmolike_interface::set_nuisance_shear_photoz,
      "Set nuisance shear photo-z bias amplitudes",
      py::arg("bias").none(false),
      py::return_value_policy::move
    );

  m.def("set_nuisance_clustering_photoz",
      [](arma::Col<double> CP, arma::Col<double> CPS) {
        using namespace cosmolike_interface;
        // A rejected stretch must not leave the proposed shifts installed.
        set_nuisance_clustering_photoz_stretch(CPS);
        set_nuisance_clustering_photoz(CP);
      },
      "Set nuisance clustering photo-z bias & stretch amplitudes",
      py::arg("bias").none(false),
      py::arg("stretch").none(false),
      py::return_value_policy::move
    );

  m.def("set_point_mass",
      [](arma::Col<double> PM) {
        cosmolike_interface::PointMass::get_instance().set_pm_vector(PM);
      },
      "Set the point mass per lens bin, in units of 10^13 Msun/h",
      py::arg("PMV").none(false)
    );

  m.def("set_log_level_debug", 
      []() {
        spdlog::set_level(spdlog::level::debug);
        log_set_level(LOG_DEBUG);
      },
      "Set the C and C++ log levels to debug"
    );

  m.def("set_log_level_info", 
      []() {
        spdlog::set_level(spdlog::level::info);
        log_set_level(LOG_INFO);
      },
      "Set the C and C++ log levels to info"
    );

  m.def("set_lens_sample",
      &cosmolike_interface::set_lens_sample,
      "Set the lens n(z) from a numpy n(z) histogram",
      py::arg("nofz").none(false)
    );

  m.def("set_source_sample",
      &cosmolike_interface::set_source_sample,
      "Set the source n(z) from a numpy n(z) histogram",
      py::arg("nofz").none(false)
    );

  // --------------------------------------------------------------------
  // reset FUNCTIONS
  // --------------------------------------------------------------------
  
  m.def("reset_bary_struct",
      &reset_bary_struct,
       "Set the Baryon Functions to not contaminate the MPS w/ Baryon effects"
    );

  // --------------------------------------------------------------------
  // COMPUTE FUNCTIONS (relevant for emulators)
  // --------------------------------------------------------------------
  m.def("compute_add_fpm_3x2pt_real_any_order",
      [](arma::Col<double> dv, 
         const int force_exclude_pm)->std::vector<double> 
      {
        using namespace cosmolike_interface;
        const DataVectorLayout layout = layout_3x2pt(Space::real);
        arma::Col<double> res = dv;
        calibrate_3x2pt_blocks(res, layout, 1 != force_exclude_pm);
        return arma::conv_to<std::vector<double>>::from(res);
      },
      "Apply the shear calibration to a full-length data vector and set the "
      "masked rows of the active probes to 0. The point mass is added "
      "first, unless force_exclude_pm = 1",
      py::arg("datavector").none(false),
      py::arg("force_exclude_pm").none(false),
      py::return_value_policy::move
    );

  m.def("compute_add_fpm_3x2pt_real_any_order_with_pcs",
      [](arma::Col<double> dv, 
         arma::Col<double> Q, 
         const int force_exclude_pm)->std::vector<double> 
      {
        using namespace cosmolike_interface;
        using stlvec = std::vector<double>;
        const DataVectorLayout layout = layout_3x2pt(Space::real);
        arma::Col<double> res = dv;
        calibrate_3x2pt_blocks(res, layout, 1 != force_exclude_pm);
        return arma::conv_to<stlvec>::from(compute_add_baryons_pcs(Q,res));
      },
      "Apply the shear calibration to a full-length data vector, set the "
      "masked rows of the active probes to 0 and add the baryon components "
      "with amplitudes Q. The point mass is added first, unless "
      "force_exclude_pm = 1",
      py::arg("datavector").none(false),
      py::arg("Q").none(false),
      py::arg("force_exclude_pm").none(false),
      py::return_value_policy::move
    );

  m.def("compute_data_vector_3x2pt_real_sizes",
      []()->std::vector<int> {
        using namespace cosmolike_interface;
        return layout_3x2pt(Space::real).sizes();
      },
      "Returns the data vector sizes of each 2pt correlation function",
      py::return_value_policy::move
    );

  // --------------------------------------------------------------------
  // COMPUTE FUNCTIONS
  // --------------------------------------------------------------------
  m.def("compute_data_vector_masked",
      []()->std::vector<double> {
        using namespace cosmolike_interface;
        using stlvec = std::vector<double>;
        return arma::conv_to<stlvec>::from(compute_3x2pt(Space::real));
      },
      "Compute theoretical data vector. Masked dimensions are filled w/ zeros",
      py::return_value_policy::move
    );

  m.def("compute_data_vector_masked_with_baryon_pcs",
      [](std::vector<double> Q)->std::vector<double> {
        using namespace cosmolike_interface;
        using stlvec = std::vector<double>;
        arma::Col<double> res = compute_3x2pt(Space::real);
        return arma::conv_to<stlvec>::from(compute_add_baryons_pcs(Q,res));
      },
      "Compute theoretical data vector, including contributions from baryonic"
      " principal components. Masked dimensions are filled w/ zeros",
      py::arg("Q").none(false),
      py::return_value_policy::move
    );

  m.def("compute_chi2",
      [](const arma::Col<double>& datavector) {
        using namespace cosmolike_interface;
        const IP& ip = IP::get_instance();
        return ip.get_chi2(datavector, layout_3x2pt(Space::real));
      },
      "Compute $\\chi^2$ given a theory data vector input",
      py::arg("datavector").none(false),
      py::return_value_policy::move
    );

  m.def("compute_baryon_pcas",
      [](std::string scenarios, std::string allsims) {
        using namespace cosmolike_interface;
        BaryonScenario::get_instance().set_scenarios(allsims, scenarios);
        return compute_baryon_pcas([]() {
          return compute_3x2pt(Space::real);
        });
      },
      "Compute baryonic principal components given a list of scenarios "
      "that contaminate the matter power spectrum. Rows that the loaded "
      "mask drops hold 0",
      py::arg("scenarios").none(false),
      py::arg("allsims").none(false),
      py::return_value_policy::move
    );

  // --------------------------------------------------------------------
  // Theoretical Cosmolike Functions
  // --------------------------------------------------------------------
  m.def("get_binning_real_space",
      // Why return an STL vector?
      // The conversion between STL vector and python np array is cleaner
      // arma:Col is cast to 2D np array with 1 column (not as nice!)
      []()->std::vector<double> {
        arma::Col<double> res = cosmolike_interface::get_binning_real_space();
        return arma::conv_to<std::vector<double>>::from(res);
      },
      "Get real space binning (theta bins)"
    );

  m.def("get_gs_redshift_bins",
      &cosmolike_interface::gs_bins,
      "Get galaxy-galaxy lensing redshift binning"
    );

  m.def("xi_pm_tomo",
      &cosmolike_interface::xi_pm_tomo_cpp,
      "Compute cosmic shear (real space) data vector at all tomographic"
      " and theta bins"
    );

  m.def("w_gammat_tomo",
      &cosmolike_interface::w_gammat_tomo_cpp,
      "Compute galaxy-galaxy lensing (real space) data vector at all"
      " tomographic and theta bins",
      py::return_value_policy::move
    );

  m.def("w_gg_tomo",
      &cosmolike_interface::w_gg_tomo_cpp,
      "Compute galaxy-galaxy clustering (real space) data vector at all"
      " tomographic and theta bins",
      py::return_value_policy::move
    );

  m.def("C_ss_tomo_limber",
      py::overload_cast<const double, const int, const int>(
        &cosmolike_interface::C_ss_tomo_limber_cpp
      ),
      "Compute shear-shear (fourier - limber) data vector at a single"
      " tomographic bin and ell value",
      py::arg("l").none(false),
      py::arg("ni").none(false).noconvert(),
      py::arg("nj").none(false).noconvert()
    );

  m.def("C_ss_tomo_limber",
      py::overload_cast<arma::Col<double>>(
        &cosmolike_interface::C_ss_tomo_limber_cpp),
      "Compute shear-shear (fourier - limber) data vector at all tomographic"
      " bins and many ell (vectorized). Returns (EE, BB); only the pairs "
      "ni <= nj are filled, the others are 0",
      py::arg("l").none(false),
      py::return_value_policy::move
    );

  m.def("C_ss_tomo",
      &cosmolike_interface::C_ss_tomo_cpp,
      "Compute FKEM cosmic-shear spectra at the requested multipoles. "
      "Returns (EE, BB) with only ni <= nj filled",
      py::arg("l").none(false),
      py::return_value_policy::move
    );

      m.def("C_gs_tomo_limber",
      py::overload_cast<const double, const int, const int>(
        &cosmolike_interface::C_gs_tomo_limber_cpp),
      "Compute shear-position (fourier - limber) data vector at a single"
      " tomographic bin and ell value",
      py::arg("l").none(false),
      py::arg("nl").none(false).noconvert(),
      py::arg("ns").none(false).noconvert()
    );

  m.def("C_gs_tomo_limber",
      py::overload_cast<arma::Col<double>>(
        &cosmolike_interface::C_gs_tomo_limber_cpp),
      "Compute shear-position (fourier - limber) data vector at all tomographic"
      " bins and many ell (vectorized)",
      py::arg("l").none(false),
      py::return_value_policy::move
    );

      m.def("C_gg_tomo_limber",
      py::overload_cast<arma::Col<double>>(
        &cosmolike_interface::C_gg_tomo_limber_cpp),
      "Compute position-position (fourier - limber) data vector"
      " at all tomographic bins and many ell (vectorized)",
      py::arg("l").none(false),
      py::return_value_policy::move
    );

  m.def("C_gg_tomo",
      py::overload_cast<arma::Col<double>>(&cosmolike_interface::C_gg_tomo_cpp),
      "Compute position-position (fourier - non-limber/limber) data vector"
      " at all tomographic bins and many ell (vectorized)",
      py::arg("l").none(false),
      py::return_value_policy::move
    );

  // --------------------------------------------------------------------
  // Derivative
  // --------------------------------------------------------------------

  m.def("dlnC_ss_dlnk_tomo_limber",
      py::overload_cast<const double, const double, const int, const int>(
        &cosmolike_interface::dlnC_ss_dlnk_tomo_limber_cpp
      ),
      "Compute dlnC_ss_dlnk (fourier - limber) derivative of the data vector",
      py::arg("k").none(false),
      py::arg("l").none(false),
      py::arg("ni").none(false).noconvert(),
      py::arg("nj").none(false).noconvert(),
      py::return_value_policy::move
    );

  m.def("dlnC_ss_dlnk_tomo_limber",
      py::overload_cast<const arma::Col<double>, const arma::Col<double>>(
        &cosmolike_interface::dlnC_ss_dlnk_tomo_limber_cpp
      ),
      "Compute dlnC_ss_dlnk (fourier - limber) derivative of the data vector",
      py::arg("k").none(false),
      py::arg("l").none(false),
      py::return_value_policy::move
    );

  m.def("rf_C_ss_tomo_limber",
      py::overload_cast<const double, const double, const int, const int>(
        &cosmolike_interface::RF_C_ss_tomo_limber_cpp
      ),
      "Cumulative response RF(k) = S(k)/S(k_hi) (fourier - limber): S(K) "
      "integrates |dlnC_ss_dlnk| over ln k up to K on the tabulated k "
      "range, whose upper end is k_hi, so RF rises from 0 to 1",
      py::arg("k").none(false),
      py::arg("l").none(false),
      py::arg("ni").none(false).noconvert(),
      py::arg("nj").none(false).noconvert(),
      py::return_value_policy::move
    );

  m.def("rf_C_ss_tomo_limber",
      py::overload_cast<const arma::Col<double>, const arma::Col<double>>(
        &cosmolike_interface::RF_C_ss_tomo_limber_cpp
      ),
      "Cumulative response RF(k) = S(k)/S(k_hi) (fourier - limber): S(K) "
      "integrates |dlnC_ss_dlnk| over ln k up to K on the tabulated k "
      "range, whose upper end is k_hi, so RF rises from 0 to 1",
      py::arg("k").none(false),
      py::arg("l").none(false),
      py::return_value_policy::move
    );

  m.def("dlnxi_dlnk_pm_tomo_limber",
      py::overload_cast<const double>(
        &cosmolike_interface::dlnxi_dlnk_pm_tomo_limber_cpp
      ),
      "Compute dlnxi_dlnk (real - limber) derivative of the data vector",
      py::arg("k").none(false),
      py::return_value_policy::move
    );

  m.def("dlnxi_dlnk_pm_tomo_limber",
      py::overload_cast<const arma::Col<double>>(
        &cosmolike_interface::dlnxi_dlnk_pm_tomo_limber_cpp
      ),
      "Compute dlnxi_dlnk (real - limber) derivative of the data vector",
      py::arg("k").none(false),
      py::return_value_policy::move
    );

  m.def("rf_xi_tomo_limber",
      py::overload_cast<const double, const int, const int, const int>(
        &cosmolike_interface::RF_xi_tomo_limber_cpp
      ),
      "Cumulative response RF(k) = S(k)/S(k_hi) (real - limber): S(K) "
      "integrates |dlnxi_dlnk| over ln k up to K on the tabulated k "
      "range, whose upper end is k_hi, so RF rises from 0 to 1",
      py::arg("k").none(false),
      py::arg("nt").none(false).noconvert(),
      py::arg("ni").none(false).noconvert(),
      py::arg("nj").none(false).noconvert(),
      py::return_value_policy::move
    );
  
  m.def("rf_xi_tomo_limber",
      py::overload_cast<const arma::Col<double>>(
        &cosmolike_interface::RF_xi_tomo_limber_cpp
      ),
      "Cumulative response RF(k) = S(k)/S(k_hi) (real - limber): S(K) "
      "integrates |dlnxi_dlnk| over ln k up to K on the tabulated k "
      "range, whose upper end is k_hi, so RF rises from 0 to 1",
      py::arg("k").none(false),
      py::return_value_policy::move
    );

  // --------------------------------------------------------------------
  // Halo model (halo.c)
  // --------------------------------------------------------------------
  m.def("hb1nu",
      &hb1nu,
      "Tinker et al. 2010 halo bias b(nu) at peak height "
      "nu = delta_c/sigma(M, a); needs nu > 0",
      py::arg("nu").none(false),
      py::arg("a").none(false)
    );

  m.def("fnu",
      &fnu,
      "Tinker et al. 2010 multiplicity function f(nu) of the halo mass "
      "function at peak height nu (0 < a < 1); needs nu > 0",
      py::arg("nu").none(false),
      py::arg("a").none(false)
    );

  m.def("conc",
      &conc,
      "Halo concentration c(m) (Bhattacharya et al. 2013, Delta = 200 "
      "mean); m in M_sun/h, a = scale factor; cold variance and growth",
      py::arg("m").none(false),
      py::arg("a").none(false)
    );

  m.def("dlognudlogm",
      &dlognudlogm,
      "Slope dln nu/dln M of the peak height (cold field, at scale factor a); "
      "M in M_sun/h",
      py::arg("M").none(false),
      py::arg("a") = 1.0
    );

  m.def("bias_norm",
      &bias_norm,
      "Halo-bias normalization int b(nu) f(nu) dnu over the tabulated "
      "mass range (cached table in a)",
      py::arg("a").none(false)
    );

  m.def("u_nfw_c",
      &u_nfw_c,
      "Fourier transform of the NFW profile; tends to 1 as k -> 0; "
      "needs k > 0 and c > 0; k in (c/H0)^-1, m in M_sun/h",
      py::arg("c").none(false),
      py::arg("k").none(false),
      py::arg("m").none(false),
      py::arg("a").none(false)
    );

  m.def("ngal",
      &ngal,
      "HOD galaxy number density of lens bin ni in (c/H0)^-3 (cached "
      "table)",
      py::arg("ni").none(false).noconvert(),
      py::arg("a").none(false)
    );

  m.def("bgal",
      &bgal,
      "HOD bias-weighted integral of lens bin ni (cached table)",
      py::arg("ni").none(false).noconvert(),
      py::arg("a").none(false)
    );

  m.def("p_gm",
      py::overload_cast<const double, const double, const int>(
        &cosmolike_interface::p_gm_cpp
      ),
      "Halo-model galaxy-matter power spectrum of lens bin ni at one "
      "(k, a); k in (c/H0)^-1, P in (c/H0)^3",
      py::arg("k").none(false),
      py::arg("a").none(false),
      py::arg("ni").none(false).noconvert()
    );

  m.def("p_gm",
      py::overload_cast<const arma::Col<double>, const double, const int>(
        &cosmolike_interface::p_gm_cpp
      ),
      "Halo-model galaxy-matter power spectrum of lens bin ni at many k, "
      "one a (vectorized)",
      py::arg("k").none(false),
      py::arg("a").none(false),
      py::arg("ni").none(false).noconvert(),
      py::return_value_policy::move
    );

  m.def("p_gg",
      py::overload_cast<const double, const double, const int, const int>(
        &cosmolike_interface::p_gg_cpp
      ),
      "Halo-model galaxy-galaxy power spectrum of lens bin ni (nj = ni) "
      "at one (k, a); k in (c/H0)^-1, P in (c/H0)^3",
      py::arg("k").none(false),
      py::arg("a").none(false),
      py::arg("ni").none(false).noconvert(),
      py::arg("nj").none(false).noconvert()
    );

  m.def("p_gg",
      py::overload_cast<const arma::Col<double>, const double,
                        const int, const int>(
        &cosmolike_interface::p_gg_cpp
      ),
      "Halo-model galaxy-galaxy power spectrum of lens bin ni (nj = ni) "
      "at many k, one a (vectorized)",
      py::arg("k").none(false),
      py::arg("a").none(false),
      py::arg("ni").none(false).noconvert(),
      py::arg("nj").none(false).noconvert(),
      py::return_value_policy::move
    );

  m.def("ia_f_red_central",
      &cosmolike_interface::ia_f_red_central_cpp,
      "Halo-model IA red-central fraction f_rc(a) of the source sample "
      "(cached table; 0 outside the source a range)",
      py::arg("a").none(false)
    );

  m.def("ia_window_2h",
      py::overload_cast<const double>(
        &cosmolike_interface::ia_window_2h_cpp
      ),
      "Halo-model IA window of the NLA 2-halo term, f_2h(k) = "
      "exp[-(k/k_2h)^2], at one k; k in (c/H0)^-1",
      py::arg("k").none(false)
    );

  m.def("ia_window_2h",
      py::overload_cast<const arma::Col<double>>(
        &cosmolike_interface::ia_window_2h_cpp
      ),
      "Halo-model IA window of the NLA 2-halo term at many k (vectorized)",
      py::arg("k").none(false),
      py::return_value_policy::move
    );

  m.def("ia_p1h_dI",
      py::overload_cast<const double, const double>(
        &cosmolike_interface::ia_p1h_dI_cpp
      ),
      "Halo-model IA 1-halo matter-intrinsic spectrum at one (k, a), "
      "signed with a_1h (the C_l cores subtract it); k in (c/H0)^-1, "
      "P in (c/H0)^3",
      py::arg("k").none(false),
      py::arg("a").none(false)
    );

  m.def("ia_p1h_dI",
      py::overload_cast<const arma::Col<double>, const double>(
        &cosmolike_interface::ia_p1h_dI_cpp
      ),
      "Halo-model IA 1-halo matter-intrinsic spectrum at many k, one a "
      "(vectorized)",
      py::arg("k").none(false),
      py::arg("a").none(false),
      py::return_value_policy::move
    );

  m.def("ia_p1h_II",
      py::overload_cast<const double, const double>(
        &cosmolike_interface::ia_p1h_II_cpp
      ),
      "Halo-model IA 1-halo intrinsic-intrinsic spectrum at one (k, a); "
      "k in (c/H0)^-1, P in (c/H0)^3",
      py::arg("k").none(false),
      py::arg("a").none(false)
    );

  m.def("ia_p1h_II",
      py::overload_cast<const arma::Col<double>, const double>(
        &cosmolike_interface::ia_p1h_II_cpp
      ),
      "Halo-model IA 1-halo intrinsic-intrinsic spectrum at many k, one a "
      "(vectorized)",
      py::arg("k").none(false),
      py::arg("a").none(false),
      py::return_value_policy::move
    );

  m.def("growfac",
      &cosmolike_interface::growfac_cpp,
      "Linear growth factor D(a), D(1) = 1 (halo-model input)",
      py::arg("a").none(false)
    );

  m.def("p_lin",
      &cosmolike_interface::p_lin_cpp,
      "Linear matter power spectrum at one (k, a); k in (c/H0)^-1, P in "
      "(c/H0)^3 (halo-model input)",
      py::arg("k").none(false),
      py::arg("a").none(false)
    );

  m.def("Pdelta",
      &cosmolike_interface::Pdelta_cpp,
      "Run-mode (nonlinear) matter power spectrum at one (k, a); k in "
      "(c/H0)^-1, P in (c/H0)^3 (halo-model input)",
      py::arg("k").none(false),
      py::arg("a").none(false)
    );

  m.def("set_HOD",
      &cosmolike_interface::set_HOD_cpp,
      "Load halo.c's built-in Coupon et al. 2012 HOD for lens bin ni (0-4). "
      "This also sets the concentration factor of the bin to 1 and replaces "
      "its linear bias b1 with the mean bias of the HOD",
      py::arg("ni").none(false).noconvert()
    );

  m.def("set_nuisance_hod",
      &cosmolike_interface::set_nuisance_hod_cpp,
      "Set the HOD {lgMmin, sigma_lgM, lgM1, lgM0, alpha, f_c} and the "
      "galaxy concentration factor gc of lens bin ni",
      py::arg("ni").none(false).noconvert(),
      py::arg("hod").none(false),
      py::arg("gc").none(false)
    );

  m.def("set_nuisance_ia_halo",
      &cosmolike_interface::set_nuisance_ia_halo_cpp,
      "Set the halo-model IA parameters: ia_halo = {a_1h, eta_1h, "
      "z_pivot}, ia_red = the four red-fraction sigmoid parameters, "
      "ia_hod = the six IA-population HOD parameters",
      py::arg("ia_halo").none(false),
      py::arg("ia_red").none(false),
      py::arg("ia_hod").none(false)
    );

  // --------------------------------------------------------------------
  // --------------------------------------------------------------------
  // CLUSTERS (4x2pt + N): INIT AND SET FUNCTIONS
  // --------------------------------------------------------------------
  // --------------------------------------------------------------------
  // Order of the init chain (see _cosmolike_prototype_base.py):
  //   initial_setup -> init_probes_cluster -> binning
  //   -> accuracy -> n(z) + init_ntomo_powerspectra -> init_survey_parameters
  //   -> init_cluster_model -> init_cluster_hmf_alpha_mode
  //   -> init_cluster_adopt_limber -> init_cluster_richness_bins
  //   -> set_cluster_zdist -> init_cluster_pairs -> init_data_cluster
  m.def("reset_cluster",
      &cosmolike_interface::reset_cluster,
      "Reset the cluster struct to its defaults (Y6 model), draw fresh cluster "
      "cache keys and clear the cluster mask/data/covariance. "
      "Called automatically by initial_setup."
    );

  m.def("init_probes_cluster",
      &cosmolike_interface::init_probes_cluster,
      "Init the probes of the joint vector by name: 4x2pt_N (gg + cg + N + "
      "cc + cs), 6x2pt_N (all), 3x2pt, N, N_cc, N_cs, cs, cc, cg",
      py::arg("possible_probes").none(false)
    );

  m.def("init_cluster_probes",
      &cosmolike_interface::init_cluster_probes,
      "Set the cluster probe flags (0/1): counts N, lensing cs, w_cc, w_cg",
      py::arg("N").none(false).noconvert(),
      py::arg("cs").none(false).noconvert(),
      py::arg("cc").none(false).noconvert(),
      py::arg("cg").none(false).noconvert()
    );

  m.def("init_cluster_model",
      &cosmolike_interface::init_cluster_model,
      "Cluster model choices: mor_model (0 = lognormal), kernel_mode "
      "(0 = volume, 1 = abundance weighted), selection_model (0 = none, "
      "1 = Y1 mass dependent, 2 = Y6 scale dependent), ytransform (0/1), "
      "include_ia (0 = off, 1 = matching NLA, 2 = A1 only with optical TATT), "
      "magnification C_c (-2 in the paper, 0 = off)",
      py::arg("mor_model").none(false).noconvert(),
      py::arg("kernel_mode").none(false).noconvert(),
      py::arg("selection_model").none(false).noconvert(),
      py::arg("ytransform").none(false).noconvert(),
      py::arg("include_ia").none(false).noconvert(),
      py::arg("magnification").none(false)
    );

  m.def("init_cluster_hmf_alpha_mode",
      &cosmolike_interface::init_cluster_hmf_alpha_mode,
      "Amplitude alpha of the Tinker 2010 cluster mass function: 0 = fixed "
      "0.368 at every z (1001.3162 Table 4; the DES convention, default), "
      "1 = alpha(z) from int b f dnu = 1 (halo.c's fnu; 3-9% lower counts "
      "at z = 0.2-0.6)",
      py::arg("hmf_alpha_mode").none(false).noconvert()
    );

  m.def("init_cluster_adopt_limber",
      &cosmolike_interface::init_cluster_adopt_limber,
      "w_cc and w_cg: 1 = Limber (default), 0 = non-Limber",
      py::arg("adopt_limber_cc").none(false).noconvert(),
      py::arg("adopt_limber_cg").none(false).noconvert()
    );

  using cosmolike_interface::cluster_column;
  using cosmolike_interface::cluster_matrix;

  m.def("init_cluster_richness_bins",
      [](const py::object& lower, const py::object& upper) {
        cosmolike_interface::init_cluster_richness_bins(
          cluster_column(lower), cluster_column(upper));
      },
      "Set the observed-richness bins [lambda_min, lambda_max)",
      py::arg("lambda_min").none(false),
      py::arg("lambda_max").none(false)
    );

  m.def("set_cluster_zdist",
      [](const py::object& table, const py::object& lower,
         const py::object& upper, int convention) {
        cosmolike_interface::set_cluster_zdist(
          cluster_matrix(table), cluster_column(lower), cluster_column(upper),
          convention);
      },
      "Set the cluster selection kernels <phi_i|z> (column 0 = z, column "
      "i+1 = bin i) and the nominal z_lambda edges of each bin; "
      "zmid_convention: 1 = the z are sample points (default), 0 = left "
      "cell edges (the DES and lighthouse tables)",
      py::arg("nofz").none(false),
      py::arg("zbin_min").none(false),
      py::arg("zbin_max").none(false),
      py::arg("zmid_convention") = 1
    );

  m.def("set_cluster_area",
      [](const py::object& area) {
        cosmolike_interface::set_cluster_area(cluster_matrix(area));
      },
      "Set the survey area of the cluster sample as a function of redshift "
      "(column 0 = z, column 1 = deg^2) for the counts; an array with zero "
      "rows restores the constant survey area",
      py::arg("area").none(false)
    );

  m.def("init_cluster_pairs",
      [](std::vector<int> cg_lens_bin) {
        cosmolike_interface::init_cluster_pairs(
          arma::conv_to<arma::Col<int>>::from(cg_lens_bin));
      },
      "Set the cluster pairs: cg_lens_bin[i] = lens bin of cluster bin i in "
      "w_cg (-1 = none); cs = all (cluster, source) pairs; cc = auto z bins",
      py::arg("cg_lens_bin").none(false)
    );

  m.def("set_nuisance_cluster_mor",
      [](const py::object& mor) {
        cosmolike_interface::set_nuisance_cluster_mor(cluster_column(mor));
      },
      "Set the mass-observable relation {ln lambda_0, A_lambda, sigma_int, "
      "B_lambda}",
      py::arg("MOR").none(false)
    );

  m.def("set_nuisance_cluster_selection",
      [](const py::object& selection) {
        cosmolike_interface::set_nuisance_cluster_selection(
          cluster_column(selection));
      },
      "Set the selection bias: Y6 {b_s1, b_s2, r_0 [Mpc/h], s3}; Y1 {b_s0, "
      "b_s1, b_s2, unused}",
      py::arg("SEL").none(false)
    );

  // static: a lambda with an empty [] may use this name without capturing it.
  static const auto joint_layout = []() {
    using namespace cosmolike_interface;
    DataVectorLayout layout(Space::real, "init_data_cluster");
    append_3x2pt_blocks(layout, Space::real);
    append_cluster_blocks(layout);
    return layout;
  };

  m.def("init_data_cluster",
      [](std::string cov, std::string mask, std::string data) {
        using namespace cosmolike_interface;
        check_cluster_state("init_data_cluster");
        IP::get_instance().set(joint_layout(), mask, data, cov);
      },
      "Load covariance matrix, mask (vec of 0/1s) and data vector of the "
      "joint vector ss, gs, gg, cg, N, cc, cs (cs in Y space when "
      "ytransform = 1)",
      py::arg("COV").none(false),
      py::arg("MASK").none(false),
      py::arg("DATA").none(false)
    );

  // --------------------------------------------------------------------
  // CLUSTERS: JOINT DATA VECTOR
  // --------------------------------------------------------------------
  m.def("compute_data_vector_cluster_sizes",
      []() { return joint_layout().sizes(); },
      "Block sizes of the joint vector (ss, gs, gg, cg, N, cc, cs)",
      py::return_value_policy::move
    );

  m.def("compute_data_vector_cluster_starts",
      []() { return joint_layout().starts(); },
      "Block starts of the joint vector (ss, gs, gg, cg, N, cc, cs)",
      py::return_value_policy::move
    );

  m.def("compute_data_vector_cluster_masked",
      []()->std::vector<double> {
        using namespace cosmolike_interface;
        const DataVectorLayout layout = joint_layout();
        arma::Col<double> dv = IP::get_instance().prediction(layout);
        fill_3x2pt_blocks(dv, layout, Space::real);
        fill_cluster_blocks(dv, layout);
        calibrate_3x2pt_blocks(dv, layout);
        calibrate_cluster_blocks(dv, layout);
        return arma::conv_to<std::vector<double>>::from(dv);
      },
      "Compute the joint theoretical data vector. Masked dimensions are "
      "filled w/ zeros",
      py::return_value_policy::move
    );

  m.def("compute_chi2_cluster",
      // std::vector: accepts the list returned by
      // compute_data_vector_cluster_masked and any numpy array (also a
      // non-contiguous view, which carma cannot borrow)
      [](std::vector<double> datavector) {
        using namespace cosmolike_interface;
        return IP::get_instance().get_chi2(
          arma::conv_to<arma::Col<double>>::from(datavector), joint_layout());
      },
      "Compute $\\chi^2$ of the joint vector given a theory data vector input",
      py::arg("datavector").none(false)
    );

  m.def("get_cluster_ytransform_matrix",
      &cosmolike_interface::compute_cluster_ytransform_matrix,
      "Park et al. 2021 matrix T (Ntheta x Ntheta) of the current theta "
      "binning: Sigma = T gamma_t",
      py::return_value_policy::move
    );

  m.def("get_cluster_selection_factor",
      &cosmolike_interface::compute_cluster_selection_factor,
      "Selection-bias factor B(theta) of eq 23, (cluster z bin, theta bin); "
      "ones unless selection_model = 2",
      py::return_value_policy::move
    );

  m.def("get_mask_cluster",
      []()->std::vector<int> {
        const cosmolike_interface::IP& measurement =
            cosmolike_interface::IP::get_instance();
        if ("init_data_cluster" != measurement.layout().init_name) {
          return {};
        }
        arma::Col<int> res = measurement.get_mask();
        return arma::conv_to<std::vector<int>>::from(res);
      },
      "Get the mask of the joint vector",
      py::return_value_policy::move
    );

  m.def("get_dv_masked_cluster",
      []()->std::vector<double> {
        const cosmolike_interface::IP& measurement =
            cosmolike_interface::IP::get_instance();
        if ("init_data_cluster" != measurement.layout().init_name) {
          return {};
        }
        arma::Col<double> res = measurement.get_dv_masked();
        return arma::conv_to<std::vector<double>>::from(res);
      },
      "Get the masked data vector of the joint vector",
      py::return_value_policy::move
    );

  m.def("get_cov_masked_cluster",
      []()->arma::Mat<double> {
        const cosmolike_interface::IP& measurement =
            cosmolike_interface::IP::get_instance();
        if ("init_data_cluster" != measurement.layout().init_name) {
          return {};
        }
        return measurement.get_cov_masked();
      },
      "Get the masked covariance of the joint vector",
      py::return_value_policy::move
    );

  m.def("get_inv_cov_masked_cluster",
      []()->arma::Mat<double> {
        const cosmolike_interface::IP& measurement =
            cosmolike_interface::IP::get_instance();
        if ("init_data_cluster" != measurement.layout().init_name) {
          return {};
        }
        return measurement.get_inv_cov_masked();
      },
      "Get the inverse masked covariance of the joint vector (inverted on "
      "the unmasked entries)",
      py::return_value_policy::move
    );

  // --------------------------------------------------------------------
  // CLUSTERS: HALO MODEL AND RADIAL KERNELS (halo_wrapper_cluster.cpp)
  // --------------------------------------------------------------------
  // Wrappers of cosmology-dependent functions call cluster_warmup() first,
  // so no lazily filled cluster table is ever built inside a threaded
  // loop. Units: a scale factor, k in (c/H0)^-1, M in Msun/h.
  m.def("cluster_warmup",
      &cluster_warmup,
      "Build every lazily filled cluster table, single-threaded"
    );

  m.def("amin_cluster",
      &amin_cluster,
      "Smallest scale factor of the support of <phi_ni|z>",
      py::arg("ni").none(false).noconvert()
    );

  m.def("amax_cluster",
      &amax_cluster,
      "Largest scale factor of the support of <phi_ni|z>",
      py::arg("ni").none(false).noconvert()
    );

  m.def("phi_cluster",
      py::overload_cast<const double, const int>(
        &cosmolike_interface::phi_cluster_cpp
      ),
      "Selection kernel <phi_ni|z> at true redshift z",
      py::arg("z").none(false),
      py::arg("ni").none(false).noconvert()
    );

  m.def("phi_cluster",
      [](const py::object& z) {
        return cosmolike_interface::phi_cluster_cpp(cluster_column(z));
      },
      "Selection kernel <phi_ni|z> of every cluster bin at many true "
      "redshifts (vectorized): array (z, cluster z bin)",
      py::arg("z").none(false),
      py::return_value_policy::move
    );

  m.def("zmid_cluster",
      &zmid_cluster,
      "Nominal midpoint of the z_lambda bin ni",
      py::arg("ni").none(false).noconvert()
    );

  m.def("nz_cluster",
      py::overload_cast<const double, const int, const int>(
        &cosmolike_interface::nz_cluster_cpp
      ),
      "Normalized true-redshift distribution of clusters in bin ni "
      "(richness bin nl for the abundance-weighted kernel)",
      py::arg("z").none(false),
      py::arg("ni").none(false).noconvert(),
      py::arg("nl").none(false).noconvert()
    );

  m.def("nz_cluster",
      [](const py::object& z) {
        return cosmolike_interface::nz_cluster_cpp(cluster_column(z));
      },
      "Normalized true-redshift distribution of clusters at many "
      "redshifts (vectorized): array (z, cluster z bin, richness bin), "
      "per unit z",
      py::arg("z").none(false),
      py::return_value_policy::move
    );

  m.def("g_cluster",
      py::overload_cast<const double, const int, const int>(
        &cosmolike_interface::g_cluster_cpp
      ),
      "Lensing efficiency of the cluster distribution (magnification)",
      py::arg("a").none(false),
      py::arg("ni").none(false).noconvert(),
      py::arg("nl").none(false).noconvert()
    );

  m.def("g_cluster",
      [](const py::object& a) {
        return cosmolike_interface::g_cluster_cpp(cluster_column(a));
      },
      "Lensing efficiency of the cluster distribution at many scale "
      "factors, 0 < a <= 1 (vectorized): array (a, cluster z bin, "
      "richness bin)",
      py::arg("a").none(false),
      py::return_value_policy::move
    );

  m.def("W_cluster",
      py::overload_cast<const double, const int, const int>(
        &cosmolike_interface::W_cluster_cpp
      ),
      "Cluster density kernel W_cluster = nz_cluster H/H0 at scale factor a",
      py::arg("a").none(false),
      py::arg("ni").none(false).noconvert(),
      py::arg("nl").none(false).noconvert()
    );

  m.def("W_cluster",
      [](const py::object& a) {
        return cosmolike_interface::W_cluster_cpp(cluster_column(a));
      },
      "Cluster density kernel W_cluster = nz_cluster H/H0 at many scale "
      "factors, 0 < a < 1 (vectorized): array (a, cluster z bin, "
      "richness bin), per unit comoving distance in c/H0",
      py::arg("a").none(false),
      py::return_value_policy::move
    );

  m.def("W_mag_cluster",
      py::overload_cast<const double, const int, const int>(
        &cosmolike_interface::W_mag_cluster_cpp
      ),
      "Cluster magnification kernel 1.5 Omega_m f_K/a g_cluster at scale "
      "factor a (without the coefficient C_c)",
      py::arg("a").none(false),
      py::arg("ni").none(false).noconvert(),
      py::arg("nl").none(false).noconvert()
    );

  m.def("W_mag_cluster",
      [](const py::object& a) {
        return cosmolike_interface::W_mag_cluster_cpp(cluster_column(a));
      },
      "Cluster magnification kernel 1.5 Omega_m f_K/a g_cluster at many "
      "scale factors, 0 < a < 1 (vectorized, without the coefficient "
      "C_c): array (a, cluster z bin, richness bin)",
      py::arg("a").none(false),
      py::return_value_policy::move
    );

  m.def("prob_richness_bin_given_m",
      py::overload_cast<const double, const double, const int>(
        &cosmolike_interface::prob_richness_bin_given_m_cpp
      ),
      "Probability that a halo of ln mass lnM (M in Msun/h) at redshift z "
      "has observed richness in bin nl (closed-form erf)",
      py::arg("lnM").none(false),
      py::arg("z").none(false),
      py::arg("nl").none(false).noconvert()
    );

  m.def("prob_richness_bin_given_m",
      [](const py::object& lnM, const py::object& z) {
        return cosmolike_interface::prob_richness_bin_given_m_cpp(
          cluster_column(lnM), cluster_column(z));
      },
      "Probability that a halo has observed richness in each richness bin "
      "on a grid of ln masses (M in Msun/h) and redshifts (vectorized): "
      "array (lnM, z, richness bin)",
      py::arg("lnM").none(false),
      py::arg("z").none(false),
      py::return_value_policy::move
    );

  m.def("ncl_richness",
      py::overload_cast<const double, const int>(
        &cosmolike_interface::ncl_richness_cpp
      ),
      "Comoving number density of clusters in richness bin nl, (c/H0)^-3",
      py::arg("a").none(false),
      py::arg("nl").none(false).noconvert()
    );

  m.def("ncl_richness",
      [](const py::object& a) {
        return cosmolike_interface::ncl_richness_cpp(cluster_column(a));
      },
      "Comoving number density of clusters at many scale factors "
      "(vectorized): array (a, richness bin) in (c/H0)^-3; 0 outside the "
      "a range of the cluster bins",
      py::arg("a").none(false),
      py::return_value_policy::move
    );

  m.def("bcl_richness",
      py::overload_cast<const double, const int>(
        &cosmolike_interface::bcl_richness_cpp
      ),
      "Richness-weighted linear bias of richness bin nl (eq 21)",
      py::arg("a").none(false),
      py::arg("nl").none(false).noconvert()
    );

  m.def("bcl_richness",
      [](const py::object& a) {
        return cosmolike_interface::bcl_richness_cpp(cluster_column(a));
      },
      "Richness-weighted linear bias (eq 21) at many scale factors "
      "(vectorized): array (a, richness bin); 0 outside the a range of "
      "the cluster bins",
      py::arg("a").none(false),
      py::return_value_policy::move
    );

  m.def("pcm_1h_richness",
      py::overload_cast<const double, const double, const int>(
        &cosmolike_interface::pcm_1h_richness_cpp
      ),
      "One-halo cluster-matter power spectrum of richness bin nl (eq 22); "
      "k in (c/H0)^-1, P in (c/H0)^3",
      py::arg("k").none(false),
      py::arg("a").none(false),
      py::arg("nl").none(false).noconvert()
    );

  m.def("pcm_1h_richness",
      [](const py::object& k, const py::object& a) {
        return cosmolike_interface::pcm_1h_richness_cpp(
          cluster_column(k), cluster_column(a));
      },
      "One-halo cluster-matter power spectrum (eq 22) on a grid of "
      "wavenumbers and scale factors (vectorized): array (k, a, richness "
      "bin); k in (c/H0)^-1, P in (c/H0)^3",
      py::arg("k").none(false),
      py::arg("a").none(false),
      py::return_value_policy::move
    );

  // --------------------------------------------------------------------
  // CLUSTERS: BIN-INDEXED ARRAYS OF THE 2D STATISTICS (NOTEBOOKS)
  // --------------------------------------------------------------------
  // The cluster analog of xi_pm_tomo / w_gammat_tomo / C_gs_tomo_limber
  // (cosmo2D_wrapper_cluster.cpp): arrays indexed by the bins themselves,
  // (theta or ell, richness bin, cluster z bin, source or lens bin), with
  // zeros outside the enumerated pairs.
  m.def("get_cs_redshift_bins",
      &cosmolike_interface::cs_bins,
      "Get cluster lensing redshift binning: row n = (cluster z bin, "
      "source bin) of cs pair n"
    );

  m.def("get_cg_redshift_bins",
      &cosmolike_interface::cg_bins,
      "Get cluster x galaxy clustering redshift binning: row n = (cluster "
      "z bin, lens bin) of cg pair n"
    );

  m.def("get_cc_richness_bins",
      &cosmolike_interface::cc_richness_bins,
      "Get cluster clustering richness binning: row n = (nl1, nl2), "
      "nl1 <= nl2, of w_cc richness pair n"
    );

  m.def("w_gammat_cluster_tomo",
      &cosmolike_interface::w_gammat_cluster_tomo_cpp,
      "Compute cluster lensing gamma_t (real space) at all tomographic,"
      " richness and theta bins, before the Y transform, the selection bias"
      " and the shear calibration: array (theta, richness bin, cluster z"
      " bin, source bin)",
      py::return_value_policy::move
    );

  m.def("w_sigma_cluster_tomo",
      &cosmolike_interface::w_sigma_cluster_tomo_cpp,
      "Compute cluster lensing (real space) as the data vector holds it at"
      " all tomographic, richness and theta bins (no mask): Sigma = Y"
      " gamma_t (gamma_t if ytransform = 0) times the selection bias and"
      " the shear calibration: array (theta, richness bin, cluster z bin,"
      " source bin)",
      py::return_value_policy::move
    );

  m.def("w_cc_tomo",
      &cosmolike_interface::w_cc_tomo_cpp,
      "Compute cluster clustering w_cc (real space) at all tomographic,"
      " richness and theta bins, before the selection bias: array (theta,"
      " richness bin 1, richness bin 2, cluster z bin); limber: 1 = Limber,"
      " 0 = non-Limber with redshift-space distortions below"
      " Ntable.LMAX_NOLIMBER",
      (py::arg("limber") = 1).none(false).noconvert(),
      py::return_value_policy::move
    );

  m.def("w_cg_tomo",
      &cosmolike_interface::w_cg_tomo_cpp,
      "Compute cluster x galaxy clustering w_cg (real space) at all"
      " tomographic, richness and theta bins, before the selection bias:"
      " array (theta, richness bin, cluster z bin, lens bin); limber:"
      " 1 = Limber, 0 = non-Limber with redshift-space distortions below"
      " Ntable.LMAX_NOLIMBER",
      (py::arg("limber") = 1).none(false).noconvert(),
      py::return_value_policy::move
    );

  m.def("N_cluster_tomo",
      &cosmolike_interface::N_cluster_tomo_cpp,
      "Compute the expected number of clusters (eq 16) at all richness and"
      " cluster z bins: array (richness bin, cluster z bin)",
      py::return_value_policy::move
    );

  m.def("C_cs_tomo_limber",
      py::overload_cast<const double, const int, const int, const int>(
        &cosmolike_interface::C_cs_tomo_limber_cpp
      ),
      "Compute cluster lensing (fourier - limber) at a single richness and"
      " tomographic bin and ell value (exact quadrature, no table)",
      py::arg("l").none(false),
      py::arg("nl").none(false).noconvert(),
      py::arg("ni").none(false).noconvert(),
      py::arg("ns").none(false).noconvert()
    );

  m.def("C_cs_tomo_limber",
      [](const py::object& ell) {
        return cosmolike_interface::C_cs_tomo_limber_cpp(cluster_column(ell));
      },
      "Compute cluster lensing (fourier - limber) at all richness and"
      " tomographic bins and many ell (vectorized): array (ell, richness"
      " bin, cluster z bin, source bin)",
      py::arg("l").none(false),
      py::return_value_policy::move
    );

  m.def("C_cc_tomo_limber",
      py::overload_cast<const double, const int, const int, const int>(
        &cosmolike_interface::C_cc_tomo_limber_cpp
      ),
      "Compute cluster clustering (fourier - limber) at a single richness"
      " pair, cluster z bin and ell value (exact quadrature, no table)",
      py::arg("l").none(false),
      py::arg("nl1").none(false).noconvert(),
      py::arg("nl2").none(false).noconvert(),
      py::arg("ni").none(false).noconvert()
    );

  m.def("C_cc_tomo_limber",
      [](const py::object& ell) {
        return cosmolike_interface::C_cc_tomo_limber_cpp(cluster_column(ell));
      },
      "Compute cluster clustering (fourier - limber) at all richness pairs"
      " and cluster z bins and many ell (vectorized): array (ell, richness"
      " bin 1, richness bin 2, cluster z bin)",
      py::arg("l").none(false),
      py::return_value_policy::move
    );

  m.def("C_cg_tomo_limber",
      py::overload_cast<const double, const int, const int, const int>(
        &cosmolike_interface::C_cg_tomo_limber_cpp
      ),
      "Compute cluster x galaxy clustering (fourier - limber) at a single"
      " richness and tomographic bin and ell value (exact quadrature, no"
      " table)",
      py::arg("l").none(false),
      py::arg("nl").none(false).noconvert(),
      py::arg("ni").none(false).noconvert(),
      py::arg("ng").none(false).noconvert()
    );

  m.def("C_cg_tomo_limber",
      [](const py::object& ell) {
        return cosmolike_interface::C_cg_tomo_limber_cpp(cluster_column(ell));
      },
      "Compute cluster x galaxy clustering (fourier - limber) at all"
      " richness and tomographic bins and many ell (vectorized): array (ell,"
      " richness bin, cluster z bin, lens bin)",
      py::arg("l").none(false),
      py::return_value_policy::move
    );

  // --------------------------------------------------------------------
  // Miscellaneous
  // --------------------------------------------------------------------
  m.def("get_mask",
      // Why return an STL vector?
      // The conversion between STL vector and python np array is cleaner
      // arma:Col is cast to 2D np array with 1 column (not as nice!)
      []()->std::vector<int>{
        const cosmolike_interface::IP& measurement =
            cosmolike_interface::IP::get_instance();
        if ("init_data_real" != measurement.layout().init_name) {
          return {};
        }
        arma::Col<int> res = measurement.get_mask();
        return arma::conv_to<std::vector<int>>::from(res);
      },
      "Get Mask Vector",
      py::return_value_policy::move
    );

  m.def("get_dv_masked",
      // Why return an STL vector?
      // The conversion between STL vector and python np array is cleaner
      // arma:Col is cast to 2D np array with 1 column (not as nice!)
      []()->std::vector<double> {
        const cosmolike_interface::IP& measurement =
            cosmolike_interface::IP::get_instance();
        if ("init_data_real" != measurement.layout().init_name) {
          return {};
        }
        arma::Col<double> res = measurement.get_dv_masked();
        return arma::conv_to<std::vector<double>>::from(res);
      },
      "Get Mask Data Vector",
      py::return_value_policy::move
    );

  m.def("get_cov_masked",
      []()->arma::Mat<double> {
        const cosmolike_interface::IP& measurement =
            cosmolike_interface::IP::get_instance();
        if ("init_data_real" != measurement.layout().init_name) {
          return {};
        }
        return measurement.get_cov_masked();
      },
      "Get Masked Covariance Matrix",
      py::return_value_policy::move
    );

  m.def("get_inv_cov_masked",
      []()->arma::Mat<double> {
        const cosmolike_interface::IP& measurement =
            cosmolike_interface::IP::get_instance();
        if ("init_data_real" != measurement.layout().init_name) {
          return {};
        }
        return measurement.get_inv_cov_masked();
      },
      "Get Masked Inverse Covariance Matrix",
      py::return_value_policy::move
    );
}

// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------

int main()
{
  std::cout << "GOODBYE" << std::endl;
  exit(1);
}
