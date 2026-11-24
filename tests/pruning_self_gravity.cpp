// Mode pruning with self-gravity: the cloud's potential is restricted to the active
// modes and enters the drive and the ionization-flux estimate (gravitational Auger
// channels, checked against the measured flux), so a pruned run follows the full one,
// isolated or in the primary frame.
#include "CrankNicolsonModes.hpp"
#include "TestUtils.hpp"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <iostream>
#include <memory>
#include <vector>

using test::require;

namespace {

int mode_index(const CrankNicolsonModes &cn, int l, int m)
{
    for (int j = 0; j < cn.n_modes; ++j)
        if (cn.modes[j].l == l && cn.modes[j].m == m)
            return j;
    throw std::runtime_error("mode not evolved");
}

CrankNicolsonModes::SelfGravityOptions sg_options()
{
    CrankNicolsonModes::SelfGravityOptions options;
    options.enabled = true;
    options.recoil = true;
    options.levels_n_max = 3;
    return options;
}

/// Isolated hole (binary = false) or a fixed q = 1 binary in the primary frame.
std::unique_ptr<CrankNicolsonModes> make(int Nr, double L, double dt, int l_max, double mu, double M_c, bool binary,
                                         double tolerance, int save_every = 100000)
{
    std::ofstream("config.toml") << "# pruning + self-gravity fixture\n";
    auto cn = std::make_unique<CrankNicolsonModes>(Nr, L, dt, 0.0, l_max, mu, M_c, binary ? 1.0 : 0.0, 0.0,
                                                   binary ? 100.0 : 0.0, false, false, save_every, 0.0, 2.0,
                                                   "config.toml");
    cn->evolve_orbit = false;
    if (binary)
        cn->configure_primary_frame();
    else
        cn->configure_isolated_black_hole(0.0);
    cn->enable_self_gravity(sg_options());
    cn->prune_tolerance = tolerance;
    cn->prune_check_every = 5;
    return cn;
}

/// 211 plus a 322 seed of amplitude c2, from the hole's levels on the grid.
Eigen::VectorXcd seeded_211(CrankNicolsonModes &cn, double c2)
{
    cn.set_initial_state_full(Eigen::VectorXcd::Zero(cn.Nr * cn.n_modes));
    cn.initialize();
    Eigen::VectorXcd psi = Eigen::VectorXcd::Zero(cn.Nr * cn.n_modes);
    psi.segment(mode_index(cn, 1, 1) * cn.Nr, cn.Nr) = cn.level_function(2, 1).cast<dcomplex>();
    psi.segment(mode_index(cn, 2, 2) * cn.Nr, cn.Nr) = c2 * cn.level_function(3, 2).cast<dcomplex>();
    return psi / std::sqrt(1.0 + c2 * c2);
}

/// Evolve the 211 + 322 state for @p steps with pruning at @p tolerance (0: every mode).
Eigen::VectorXcd evolve(bool binary, double tolerance, int steps, int *active = nullptr, int *n_modes = nullptr,
                        int *initial_active = nullptr)
{
    const double mu = 0.5, M_c = 0.2;
    auto probe = make(641, 160.0, 1.0, 4, mu, M_c, binary, 0.0);
    const Eigen::VectorXcd psi0 = seeded_211(*probe, 0.1);
    auto cn = make(641, 160.0, 1.0, 4, mu, M_c, binary, tolerance);
    cn->set_initial_state_full(psi0);
    cn->initialize();
    if (initial_active)
        *initial_active = cn->active_mode_count();
    cn->run(1, 120.0);
    cn->t.resize(steps + 2);
    for (int s = 2; s <= steps + 1; ++s)
        cn->step(s);
    for (int j = 0; j < cn->n_modes; ++j)
        if (!cn->mode_is_active(j))
            require(cn->psi.segment(j * cn->Nr, cn->Nr).squaredNorm() == 0.0, "An inactive mode is not at zero");
    if (active)
        *active = cn->active_mode_count();
    if (n_modes)
        *n_modes = cn->n_modes;
    Eigen::VectorXcd result = cn->psi;
    // On the grid's weights, so the norms below are the physical ones.
    for (Eigen::Index k = 0; k < result.size(); ++k)
        result[k] *= std::sqrt(cn->node_weight[k % cn->Nr]);
    return result;
}

/// Pruned against full evolution: the error is of order sqrt(tolerance) in amplitude, as without
/// self-gravity (tests/pruning.cpp), and falls with the tolerance. (Without self-gravity the same
/// binary gives 2.5e-3 at 1e-8: the cloud's potential adds little to the pruning error.)
void compare(bool binary)
{
    test::ScratchDir dir(binary ? "primary" : "isolated");
    const int steps = 300;
    const Eigen::VectorXcd full = evolve(binary, 0.0, steps);
    double previous = 1.0;
    for (const double tolerance : binary ? std::vector<double>{1e-8} : std::vector<double>{1e-8, 1e-10})
    {
        int active = 0, n_modes = 0, initial = 0;
        const Eigen::VectorXcd pruned = evolve(binary, tolerance, steps, &active, &n_modes, &initial);
        const double error = (pruned - full).norm() / full.norm();
        std::cout << "  " << (binary ? "primary frame" : "isolated") << ", tolerance " << tolerance << ": " << active
                  << "/" << n_modes << " modes active (" << initial << " at the start), |pruned - full| / |full| = "
                  << error << "\n";
        // The companion's tide reaches every mode within the run; the isolated cloud leaves some empty.
        require((binary ? initial : active) < n_modes, "Pruning kept every mode");
        require(error < 30 * std::sqrt(tolerance), "The pruned self-gravity run departs from the full one");
        require(error < previous, "The error does not fall with the tolerance");
        previous = error;
    }
}

// The estimate of the outgoing flux that keeps radiating modes active includes the cloud's own
// channels: 322 + 322 -> 211 + an l = 3 wave (E = 2 E_322 - E_211 > 0). Against the flux measured
// through r_ex once the wave has arrived, with an absorbing outer layer, averaged over the beats of a
// state that starts on the hole's bare levels.
void auger_flux_estimate()
{
    test::ScratchDir dir("auger_flux");
    const double mu = 0.8, M_c = 0.02, L = 225.0;
    const int Nr = 1201, steps = 2000;
    auto probe = make(Nr, L, 1.0, 3, mu, M_c, false, 0.0);
    const Eigen::VectorXcd psi0 = seeded_211(*probe, 0.3);
    auto cn = make(Nr, L, 1.0, 3, mu, M_c, false, 0.0);
    cn->build_cap(0.8, 0.0, 6);
    cn->enable_cap_per_mode(1e-10, 20, 0.0);
    cn->set_initial_state_full(psi0);
    cn->initialize();
    cn->run(1, 0.65 * L);
    cn->t.resize(steps + 2);
    const int j33 = mode_index(*cn, 3, 3);
    const std::vector<double> first = cn->predicted_ionization_flux();
    double total = 0.0;
    for (const double f : first)
        total += f;
    require(first[j33] > 0.999 * total, "The self-gravity flux estimate is not in the (3, 3) mode");
    double measured = 0.0, predicted = 0.0;
    int n_measured = 0, n_predicted = 0;
    for (int s = 2; s <= steps + 1; ++s)
    {
        cn->step(s);
        if (s < 1200)
            continue;
        if (s % 10 == 0)
        {
            measured += cn->extraction_flux()[j33];
            ++n_measured;
        }
        if (s % 100 == 0)
        {
            predicted += cn->predicted_ionization_flux()[j33];
            ++n_predicted;
        }
    }
    measured /= n_measured;
    predicted /= n_predicted;
    std::cout << "  (3, 3) flux: estimated " << predicted << ", measured at r_ex " << measured << " (ratio "
              << measured / predicted << ")\n";
    require(measured > 0.4 * predicted && measured < 2.0 * predicted,
            "The self-gravity flux estimate disagrees with the measured Auger flux");
}

// A pruned self-gravity run in the primary frame resumes bitwise: the stored active set and
// W[psi^n-1] are rebuilt on the active pairs.
void resume_is_exact()
{
    const auto run_in = [](const std::string &name, int steps) {
        test::ScratchDir dir(name);
        auto probe = make(641, 160.0, 1.0, 4, 0.5, 0.2, true, 0.0);
        const Eigen::VectorXcd psi0 = seeded_211(*probe, 0.1);
        auto cn = make(641, 160.0, 1.0, 4, 0.5, 0.2, true, 1e-8, 10);
        cn->set_initial_state_full(psi0);
        cn->initialize();
        cn->run(steps, 120.0);
        return test::simulation_folder(dir.path());
    };
    const auto read = [](const std::filesystem::path &folder, const char *name) {
        std::ifstream in(folder / name);
        return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    };
    const std::filesystem::path full = run_in("resume_full", 61), part = run_in("resume_part", 31);
    {
        test::ScratchDir dir("resume_continue");
        auto cn = make(641, 160.0, 1.0, 4, 0.5, 0.2, true, 1e-8, 10);
        cn->initialize();
        cn->resume(part.string(), 61, 120.0);
    }
    for (const char *name : {"norms.txt", "self_gravity.txt", "active_modes.txt", "flux.txt"})
        require(read(part, name) == read(full, name), std::string("Resumed ") + name + " differs from the uninterrupted run");
    require(read(full, "active_modes.txt").find('\n') != read(full, "active_modes.txt").rfind('\n'),
            "The active set never changed: the resume test does not cover a change");
}

void isolated_matches_full() { compare(false); }
void primary_frame_matches_full() { compare(true); }

} // namespace

int main()
{
    return test::run_all(std::pair{"Auger flux estimate", &auger_flux_estimate},
                         std::pair{"isolated hole", &isolated_matches_full},
                         std::pair{"primary frame", &primary_frame_matches_full},
                         std::pair{"resume", &resume_is_exact});
}
