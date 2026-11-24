/**
 * @file estimate_lmax_main.cpp
 * @brief Before a run: which multipoles carry the outgoing flux of its initial state.
 *
 * Usage:
 * @code
 *   EstimateLmax config.toml initial_modes.bin [l_probe] [flux_tolerance] [min_rate]
 * @endcode
 *
 * The run's configuration is set up with l_max = l_probe (default max(16, 2 l_max)), the companion
 * at full strength (no startup ramp) and the initial state, and the golden-rule estimate of the
 * outgoing flux that mode pruning uses (CrankNicolsonModes::predicted_ionization_flux(): every
 * coupling of the populated modes into the continuum of each mode, through the binary's multipoles
 * and, with self-gravity, the cloud's own cross terms) is evaluated for every mode up to l_probe.
 * It prints the flux carried by each l and by each m, and the smallest l_max that leaves out less
 * than flux_tolerance (default 1e-3) of the total. The binary's channels of a source whose rate
 * (outgoing particles per particle of the source, per M) is below min_rate (default 0) are left out
 * of that choice: a relative precision means nothing for a flux nothing else notices. Only the
 * operator of the populated modes is built (pruning's initial selection), so a large l_probe
 * stays cheap.
 *
 * It is an estimate at t = 0: the sources are the modes of the initial state at their current
 * frequencies; channels opened later (by modes the evolution populates) are not in it, and a
 * continuum wave still classically forbidden at the box edge is not counted.
 */
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <Eigen/Core>
#include <omp.h>
#include "Config.hpp"
#include "CrankNicolsonModes.hpp"
#include "InitialData.hpp"

int main(int argc, char **argv)
{
    if (argc < 3 || argc > 6)
    {
        std::cerr << "Usage: " << argv[0] << " config.toml initial_modes.bin [l_probe] [flux_tolerance] [min_rate]\n";
        return 1;
    }
    const std::string config_file = argv[1];
    Config cfg = load_config(config_file);
    const int l_probe = argc > 3 ? std::atoi(argv[3]) : std::max(16, 2 * cfg.l_max);
    const double tolerance = argc > 4 ? std::atof(argv[4]) : 1e-3;
    const double min_rate = argc > 5 ? std::atof(argv[5]) : 0.0;
    if (l_probe < cfg.l_max || !(tolerance > 0.0 && tolerance < 1.0))
    {
        std::cerr << "l_probe must be >= the run's l_max and 0 < flux_tolerance < 1\n";
        return 1;
    }
    if (cfg.threads > 0)
        omp_set_num_threads(cfg.threads);
    Eigen::setNbThreads(omp_get_max_threads());

    // No sinks (they do not enter the estimate) and no ramp: the companion at full strength.
    CrankNicolsonModes solver(cfg.N, cfg.L, cfg.dt, cfg.epsilon, l_probe, cfg.mu, cfg.M_c, cfg.q, cfg.a, cfg.R,
                              cfg.counter, false, cfg.save_every, 0.0, cfg.epsilon_smear, config_file);
    if (cfg.grid.type != "uniform")
        solver.set_radial_grid(make_radial_grid(cfg.N, cfg.L, cfg.epsilon, cfg.grid));
    if (!cfg.secondary_potential)
        solver.configure_isolated_black_hole(cfg.frame == "primary" ? 0.0 : cfg.q / (1.0 + cfg.q) * cfg.R);
    else if (cfg.frame == "primary")
        solver.configure_primary_frame();
    solver.set_initial_state_full(load_initial_modes_binary(argv[2], solver.modes, solver.r, solver.uniform_radial_grid()));
    solver.evolve_orbit = false;
    solver.reference_energy = cfg.energy_reference ? -0.5 * cfg.mu * cfg.mu * cfg.mu / (cfg.n * cfg.n) : 0.0;
    // Pruning only to build the operator of the populated modes: a tolerance that keeps the seed.
    solver.prune_tolerance = cfg.pruning ? cfg.prune_tolerance : 1e-8;
    solver.prune_flux_tolerance = 0.0;
    if (cfg.self_gravity)
    {
        CrankNicolsonModes::SelfGravityOptions options;
        options.enabled = true;
        // The run's cloud multipoles, not those of the probe's l_max.
        options.l_max = cfg.sg_l_max >= 0 ? cfg.sg_l_max : 2 * cfg.l_max;
        options.recoil = cfg.sg_recoil;
        options.recoil_taper = cfg.sg_recoil_taper;
        options.accretion_recoil = false;
        options.levels_n_max = cfg.sg_levels_n_max;
        solver.enable_self_gravity(options);
    }
    solver.initialize();

    // Each source at the frequency of its own block; the binary's channels source by source (they
    // add up, each at its own energies), and the cloud's cross terms apart.
    const Eigen::VectorXcd state = solver.psi;
    std::vector<double> share(solver.n_modes, 0.0);
    double norm = 0.0;
    for (int j = 0; j < solver.n_modes; ++j)
    {
        for (int i = 0; i < solver.Nr; ++i)
            share[j] += solver.node_weight[i] * std::norm(state[j * solver.Nr + i]);
        norm += share[j];
    }
    std::vector<double> flux(solver.n_modes, 0.0);
    std::vector<std::string> source_lines;
    for (int k = 0; k < solver.n_modes; ++k)
    {
        if (!(share[k] > solver.prune_tolerance * norm))
            continue;
        solver.psi.setZero();
        solver.psi.segment(static_cast<Eigen::Index>(k) * solver.Nr, solver.Nr) =
            state.segment(static_cast<Eigen::Index>(k) * solver.Nr, solver.Nr);
        const std::vector<double> alone = solver.predicted_ionization_flux(true, false, true);
        double f = 0.0, best = 0.0;
        int best_l = 0;
        std::map<int, double> by_l_alone;
        for (int j = 0; j < solver.n_modes; ++j)
        {
            f += alone[j];
            by_l_alone[solver.modes[j].l] += alone[j];
        }
        for (const auto &[l, v] : by_l_alone)
            if (v > best)
            {
                best = v;
                best_l = l;
            }
        // share[k] is in particles (node-weighted |U|^2, N = M_c / mu); the flux is mu times a particle flux.
        const double rate = f / (cfg.mu * share[k]);
        std::ostringstream line;
        line << "  binary, from (" << solver.modes[k].l << "," << solver.modes[k].m << "): mass flux " << std::scientific
             << std::setprecision(3) << f << ", rate " << rate << " per M"
             << (f > 0.0 ? ", mostly into l = " + std::to_string(best_l) : std::string())
             << (rate < min_rate ? "  (below min_rate: left out)" : "");
        source_lines.push_back(line.str());
        if (rate >= min_rate)
            for (int j = 0; j < solver.n_modes; ++j)
                flux[j] += alone[j];
    }
    solver.psi = state;
    const std::vector<double> cloud_flux = solver.predicted_ionization_flux(false, true, true);
    double cloud_total = 0.0;
    for (int j = 0; j < solver.n_modes; ++j)
    {
        flux[j] += cloud_flux[j];
        cloud_total += cloud_flux[j];
    }
    double total = 0.0;
    std::map<int, double> by_l, by_m;
    for (int j = 0; j < solver.n_modes; ++j)
    {
        total += flux[j];
        by_l[solver.modes[j].l] += flux[j];
        by_m[solver.modes[j].m] += flux[j];
    }

    std::cout << "\nOutgoing-flux estimate of the initial state (" << argv[2] << "), modes up to l = " << l_probe
              << ", run l_max = " << cfg.l_max << "\n";
    std::cout << "q = " << cfg.q << ", R = " << cfg.R << (cfg.counter ? ", counter-rotating" : ", co-rotating")
              << ", frame " << cfg.frame << ", Omega = " << solver.Omega << ", self-gravity "
              << (cfg.self_gravity ? "on" : "off") << "\n";
    std::cout << "Populated modes (sources):";
    for (int j = 0; j < solver.n_modes; ++j)
        if (share[j] > solver.prune_tolerance * norm)
            std::cout << " (" << solver.modes[j].l << "," << solver.modes[j].m << ") " << std::setprecision(3)
                      << share[j] / norm;
    std::cout << "\nBy source (rate = outgoing particles per particle of the source, per M):\n";
    for (const auto &line : source_lines)
        std::cout << line << "\n";
    std::cout << "  cloud's own channels (self-gravity cross terms, e.g. 322 + 322 -> 211 + l = 3): mass flux "
              << std::scientific << std::setprecision(3) << cloud_total << "\n";
    std::cout << "\nTotal mass flux " << std::scientific << std::setprecision(4) << total
              << " (units of flux.txt; M_c per M)\n";
    if (!(total > 0.0))
    {
        std::cout << (min_rate > 0.0 ? "Nothing radiates at t = 0 above min_rate: the run's l_max is enough.\n"
                                     : "No mode radiates at t = 0 (every source is below the ionization threshold).\n");
        return 0;
    }

    std::cout << "\n   l   flux share  beyond l   strongest m\n";
    double above = total;
    int recommended = -1;
    for (int l = 0; l <= l_probe; ++l)
    {
        above -= by_l[l];
        int best_m = 0;
        double best = -1.0;
        for (int j = 0; j < solver.n_modes; ++j)
            if (solver.modes[j].l == l && flux[j] > best)
            {
                best = flux[j];
                best_m = solver.modes[j].m;
            }
        std::cout << std::setw(4) << l << "  " << std::scientific << std::setprecision(2) << by_l[l] / total << "  "
                  << std::max(above, 0.0) / total << "  " << std::setw(5) << best_m << (l == cfg.l_max ? "   <- run l_max" : "")
                  << "\n";
        if (recommended < 0 && above <= tolerance * total)
            recommended = l;
    }
    std::cout << "\n   m   flux share\n";
    for (const auto &[m, f] : by_m)
        if (f > 1e-6 * total)
            std::cout << std::setw(4) << m << "  " << std::scientific << std::setprecision(2) << f / total << "\n";

    std::cout << "\nl_max for less than " << tolerance << " of the flux left out: ";
    if (recommended < 0 || above > tolerance * total)
        std::cout << "more than " << l_probe << " (raise l_probe)\n";
    else
        std::cout << recommended << (recommended > cfg.l_max ? "  (the run's l_max is too low)" : "  (the run's l_max is enough)")
                  << "\n";
    return 0;
}
