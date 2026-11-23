// Primary-centred frame of a fixed binary ([binary] frame = "primary"): the
// fictitious free-fall field cancels the companion's interior dipole, a cloud
// at rest on the primary does not drift, self-gravity runs in it, and the
// configuration is validated.
#include "Config.hpp"
#include "CrankNicolsonModes.hpp"
#include "TestUtils.hpp"
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>

using test::close;
using test::require;

namespace {

constexpr double kQ = 1.0, kR = 60.0, kMu = 0.5;

/// Fixed binary, no ramp. primary: configure_primary_frame(); naive: R1 = 0, R2 = R
/// by hand, i.e. the companion's potential about the primary without the fictitious field.
std::unique_ptr<CrankNicolsonModes> make_binary(int Nr, double L, double dt, int l_max, bool primary, bool naive)
{
    std::ofstream("fixture.toml") << "# primary-frame fixture\n";
    auto cn = std::make_unique<CrankNicolsonModes>(Nr, L, dt, 0.0, l_max, kMu, 0.01, kQ, 0.0, kR, false, false, 1000,
                                                   0.0, 2.0, "fixture.toml");
    cn->evolve_orbit = false;
    if (primary)
        cn->configure_primary_frame();
    if (naive)
    {
        cn->R1 = 0.0;
        cn->R2 = kR;
    }
    return cn;
}

int mode_index(const CrankNicolsonModes &cn, int l, int m)
{
    for (int j = 0; j < cn.n_modes; ++j)
        if (cn.modes[j].l == l && cn.modes[j].m == m)
            return j;
    throw std::runtime_error("mode not evolved");
}

Eigen::VectorXcd hydrogen_1s(const CrankNicolsonModes &cn)
{
    Eigen::VectorXcd psi = Eigen::VectorXcd::Zero(cn.Nr * cn.n_modes);
    const int j = mode_index(cn, 0, 0);
    for (int i = 1; i < cn.Nr - 1; ++i)
        psi[j * cn.Nr + i] = cn.r[i] * std::exp(-kMu * kMu * cn.r[i]);
    double n2 = 0.0;
    for (int k = 0; k < psi.size(); ++k)
        n2 += cn.node_weight[k % cn.Nr] * std::norm(psi[k]);
    return psi / std::sqrt(n2);
}

/// Share of the norm in l = 1.
double l1_population(const CrankNicolsonModes &cn)
{
    double n = 0.0, total = 0.0;
    for (int j = 0; j < cn.n_modes; ++j)
        for (int i = 0; i < cn.Nr; ++i)
        {
            const double density = cn.node_weight[i] * std::norm(cn.psi[j * cn.Nr + i]);
            total += density;
            if (cn.modes[j].l == 1)
                n += density;
        }
    return n / total;
}

void start(CrankNicolsonModes &cn, const Eigen::VectorXcd &psi, int steps)
{
    cn.set_initial_state_full(psi);
    cn.initialize();
    cn.run(1, 0.9 * cn.L);
    cn.t.resize(steps + 2);
}

// The (0,0)-(1,+-1) entries of V are the dipolar (L = 1) coupling. About the primary
// the companion's L = 1 profile is q/(1+q) r/R^2 inside R and q/(1+q) R/r^2 outside;
// the free-fall field subtracts q/(1+q) r/R^2 everywhere.
void interior_dipole_cancels()
{
    test::ScratchDir dir("couplings");
    auto frame = make_binary(241, 120.0, 1.0, 2, true, false);
    auto naive = make_binary(241, 120.0, 1.0, 2, false, true);
    for (auto *cn : {frame.get(), naive.get()})
    {
        cn->set_initial_state_full(Eigen::VectorXcd::Zero(cn->Nr * cn->n_modes));
        cn->initialize();
    }
    close(frame->R1, 0.0, 0.0, "Primary not at the origin");
    close(frame->R2, kR, 1e-14, "Companion not at R");
    const SparseComplex Vf = frame->V(), Vn = naive->V();
    const double scale = Vn.norm();
    int inside = 0, outside = 0;
    for (const int m : {1, -1})
    {
        const int s = mode_index(*frame, 0, 0), p = mode_index(*frame, 1, m);
        for (int i = 1; i < frame->Nr - 1; ++i)
        {
            const double r = frame->r[i];
            const dcomplex f = Vf.coeff(s * frame->Nr + i, p * frame->Nr + i);
            const dcomplex n = Vn.coeff(s * frame->Nr + i, p * frame->Nr + i);
            if (r < kR - 1e-9)
            {
                require(std::abs(f) < 1e-14 * scale, "Interior dipole survives in the primary frame");
                require(std::abs(n) > 1e-6 * scale * r / kR, "Fixture has no interior dipole to cancel");
                ++inside;
            }
            else if (r > kR + 1e-9)
            {
                // f / n = (R/r^2 - r/R^2) / (R/r^2) = 1 - (r/R)^3.
                const double ratio = 1.0 - std::pow(r / kR, 3);
                require(std::abs(f - ratio * n) < 1e-12 * std::abs(n) * std::max(1.0, std::abs(ratio)),
                        "Exterior dipole is not the companion's minus the uniform field");
                ++outside;
            }
        }
    }
    require(inside > 10 && outside > 10, "Fixture does not sample both sides of the companion");
    // Every other multipole is the companion's own about the primary.
    SparseComplex diff = Vf - Vn;
    for (int k = 0; k < diff.outerSize(); ++k)
        for (SparseComplex::InnerIterator it(diff, k); it; ++it)
            if (std::abs(it.value()) > 1e-14 * scale)
            {
                const int la = frame->modes[it.row() / frame->Nr].l, lb = frame->modes[it.col() / frame->Nr].l;
                require(std::abs(la - lb) == 1, "The frame changed a non-dipolar coupling");
            }
}

// A 1s cloud on the primary: in the free-fall frame the companion's tidal field only
// stretches it, while without the fictitious field a uniform field mu a, a = q/R^2,
// pulls the cloud off the hole and mixes in l = 1 (linear Stark polarisation).
void cloud_does_not_drift()
{
    test::ScratchDir dir("drift");
    const int steps = 100;
    double population[2];
    for (int k = 0; k < 2; ++k)
    {
        auto cn = make_binary(801, 80.0, 1.0, 2, k == 0, k == 1);
        start(*cn, hydrogen_1s(*cn), steps);
        for (int s = 2; s <= steps + 1; ++s)
            cn->step(s);
        population[k] = l1_population(*cn);
    }
    // Static polarisation of 1s: centroid shift d = 4.5 a / mu^6 (a0 = 1/mu^2, force unit mu^5),
    // l = 1 population (mu^2 d)^2 / 3; the sudden switch-on makes d oscillate between 0 and ~2 d.
    const double d = 4.5 * kQ / (kR * kR) / std::pow(kMu, 6);
    const double expected = std::pow(kMu * kMu * d, 2) / 3.0;
    std::cout << "  l = 1 population: primary frame " << population[0] << ", without the field "
              << population[1] << " (static polarisation " << expected << ")\n";
    require(population[1] > 0.05 * expected && population[1] < 20.0 * expected,
            "Without the fictitious field the companion's uniform field should polarise the cloud");
    require(population[0] < 1e-4 * population[1], "The cloud is polarised in the primary frame");
}

// Self-gravity needs the hole at the origin: allowed in the primary frame, refused in the COM frame.
void self_gravity_in_binary()
{
    test::ScratchDir dir("sg");
    CrankNicolsonModes::SelfGravityOptions options;
    options.enabled = true;
    options.levels_n_max = 3;
    {
        auto cn = make_binary(201, 80.0, 1.0, 2, true, false);
        cn->enable_self_gravity(options);
        start(*cn, hydrogen_1s(*cn), 4);
        for (int s = 2; s <= 5; ++s)
            cn->step(s);
        require(std::isfinite(cn->psi.norm()), "Self-gravity run in the primary frame failed");
    }
    {
        auto cn = make_binary(201, 80.0, 1.0, 2, false, false);
        cn->enable_self_gravity(options);
        cn->set_initial_state_full(hydrogen_1s(*cn));
        bool threw = false;
        try { cn->initialize(); } catch (const std::invalid_argument &) { threw = true; }
        require(threw, "Self-gravity accepted a COM-frame binary");
    }
    {
        auto cn = make_binary(201, 80.0, 1.0, 2, true, false);
        cn->evolve_orbit = true;
        cn->set_initial_state_full(hydrogen_1s(*cn));
        bool threw = false;
        try { cn->initialize(); } catch (const std::invalid_argument &) { threw = true; }
        require(threw, "The primary frame accepted an evolving orbit");
    }
}

bool loads(const std::string &text)
{
    std::ofstream("config.toml", std::ios::trunc) << text;
    try { load_config("config.toml"); } catch (const std::invalid_argument &) { return false; }
    return true;
}

void config_validation()
{
    test::ScratchDir dir("config");
    const std::string base = "[binary]\nq = 0.25\nR = 100.0\n";
    require(loads(base), "Base config failed");
    std::ofstream("config.toml", std::ios::trunc) << base;
    require(load_config("config.toml").frame == "com", "Default frame is not the centre of mass");
    require(loads(base + "frame = \"primary\"\n"), "frame = primary rejected");
    require(!loads(base + "frame = \"secondary\"\n"), "Unknown frame accepted");
    require(!loads(base + "frame = \"primary\"\n[simulation]\nevolve_orbit = true\n"),
            "frame = primary accepted evolve_orbit");
    require(!loads(base + "[self_gravity]\nenabled = true\n"), "Self-gravity accepted in the COM frame");
    require(loads(base + "frame = \"primary\"\n[self_gravity]\nenabled = true\n"),
            "Self-gravity rejected in the primary frame");
}

} // namespace

int main()
{
    return test::run_all(std::pair{"interior dipole cancels", &interior_dipole_cancels},
                         std::pair{"cloud does not drift", &cloud_does_not_drift},
                         std::pair{"self-gravity in a binary", &self_gravity_in_binary},
                         std::pair{"config validation", &config_validation});
}
