// Primary-centred frame of a fixed binary ([binary] frame = "primary"): the
// fictitious free-fall field cancels the companion's interior dipole, a cloud
// at rest on the primary does not drift, self-gravity runs in it, the torque
// the orbit loses follows the cloud's motion, the orbit evolves, and the
// configuration is validated.
#include "Config.hpp"
#include "CrankNicolsonModes.hpp"
#include "TestUtils.hpp"
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <vector>

using test::close;
using test::require;

namespace {

constexpr double kQ = 1.0, kR = 60.0, kMu = 0.5;

/// Fixed binary, no ramp. primary: configure_primary_frame(); naive: R1 = 0, R2 = R
/// by hand, i.e. the companion's potential about the primary without the fictitious field.
std::unique_ptr<CrankNicolsonModes> make_binary(int Nr, double L, double dt, int l_max, bool primary, bool naive,
                                                bool absorption = false)
{
    std::ofstream("fixture.toml") << "# primary-frame fixture\n";
    auto cn = std::make_unique<CrankNicolsonModes>(Nr, L, dt, 0.0, l_max, kMu, 0.01, kQ, 0.0, kR, false, absorption,
                                                   1000, 0.0, 2.0, "fixture.toml");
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
        cn->enable_self_gravity(options);
        cn->set_initial_state_full(hydrogen_1s(*cn));
        bool threw = false;
        try { cn->initialize(); } catch (const std::invalid_argument &) { threw = true; }
        require(threw, "Self-gravity accepted an evolving orbit");
    }
}

/// 1s plus a little 2p(m = +1) and 2p(m = -1): a dipole that turns at E_2p - E_1s, not with the binary.
Eigen::VectorXcd sloshing_cloud(const CrankNicolsonModes &cn)
{
    Eigen::VectorXcd psi = hydrogen_1s(cn);
    const int up = mode_index(cn, 1, 1), down = mode_index(cn, 1, -1);
    const double a = 1.0 / (kMu * kMu); // Bohr radius
    for (int i = 1; i < cn.Nr - 1; ++i)
    {
        const double u = cn.r[i] * cn.r[i] / (a * a) * std::exp(-cn.r[i] / (2.0 * a)) * std::sqrt(1.0 / a) / 4.9;
        psi[up * cn.Nr + i] += 0.3 * u;
        psi[down * cn.Nr + i] += std::polar(0.15, 0.7) * u;
    }
    double n2 = 0.0;
    for (int k = 0; k < psi.size(); ++k)
        n2 += cn.node_weight[k % cn.Nr] * std::norm(psi[k]);
    return psi / std::sqrt(n2);
}

// The torque of the holes on the cloud about the centre of mass rests on the cloud's forces:
// F2 enters through (R x F2)_z = tau2 and F1 = -M1 mu <r^/r^2>. Ehrenfest checks both: the
// mass dipole D = mu <r> obeys D'' = F1 + F2 - m a1 (the frame's field), so
// (R x D'')_z = (R x F1)_z + tau2 at every step, for a cloud whose dipole does not co-rotate.
void orbit_torque_follows_the_cloud(bool absorption)
{
    test::ScratchDir dir(absorption ? "ehrenfest_sinks" : "ehrenfest");
    const int steps = 400;
    auto cn = make_binary(1201, 120.0, 0.5, 3, true, false, absorption);
    if (absorption)
        cn->dipole_absorption = true;
    start(*cn, sloshing_cloud(*cn), steps);
    const double M = cn->M1 + cn->M2, a1 = cn->M2 / (kR * kR);
    // With sinks: D' = <p> - mu Re<r Gamma>, <p>' = F - P_abs, so D'' = F - P_abs - (mu Re<r Gamma>)'.
    std::vector<double> X, Y, SX, SY, theta, lhs_force, tau_orbit, tau_frame, kick;
    for (int s = 2; s <= steps + 1; ++s)
    {
        cn->step(s);
        // Dipole on fixed axes: the companion's direction and its tangent at theta = 0.
        double x = 0.0, y = 0.0, radial = 0.0, dipole_t = 0.0, pull_t = 0.0, p_r = 0.0, p_t = 0.0, s_r = 0.0, s_t = 0.0;
        cn->cloud_moment(cn->psi, 1, -cn->theta, x, y);
        cn->cloud_moment(cn->psi, 1, 0.0, radial, dipole_t);
        cn->cloud_moment(cn->psi, -2, 0.0, radial, pull_t);
        cn->absorbed_momentum_rate(cn->psi, p_r, p_t);
        cn->absorbed_dipole_rate(cn->psi, s_r, s_t);
        const double c = std::cos(cn->theta), sn = std::sin(cn->theta);
        const double tau2 = cn->binary_torque(cn->psi) - a1 * dipole_t;
        X.push_back(x);
        Y.push_back(y);
        SX.push_back(c * s_r - sn * s_t);
        SY.push_back(sn * s_r + c * s_t);
        theta.push_back(cn->theta);
        lhs_force.push_back(-cn->M1 * kR * pull_t + tau2 - kR * p_t);
        kick.push_back(kR * p_t);
        tau_orbit.push_back(cn->primary_frame_orbit_torque(cn->psi));
        tau_frame.push_back(cn->binary_torque(cn->psi));
    }
    double worst = 0.0, scale = 0.0, frame_gap = 0.0, kick_max = 0.0;
    for (std::size_t n = 1; n + 1 < X.size(); ++n)
    {
        const double dt2 = cn->dt * cn->dt;
        const double Xpp = (X[n + 1] - 2.0 * X[n] + X[n - 1]) / dt2 + (SX[n + 1] - SX[n - 1]) / (2.0 * cn->dt);
        const double Ypp = (Y[n + 1] - 2.0 * Y[n] + Y[n - 1]) / dt2 + (SY[n + 1] - SY[n - 1]) / (2.0 * cn->dt);
        const double R_cross_Dpp = kR * (std::cos(theta[n]) * Ypp - std::sin(theta[n]) * Xpp);
        worst = std::max(worst, std::abs(R_cross_Dpp - lhs_force[n]));
        scale = std::max(scale, std::abs(R_cross_Dpp));
        frame_gap = std::max(frame_gap, std::abs(tau_orbit[n] - tau_frame[n]));
        kick_max = std::max(kick_max, std::abs(kick[n]));
    }
    std::cout << "  max |R x D''| = " << scale << ", max |R x (F1 + F2 - P_abs) - R x D''| = " << worst
              << ", max |R x P_abs| = " << kick_max << "; centre-of-mass torque differs from the frame's by up to "
              << frame_gap << "\n";
    require(scale > 0.0 && worst < 1e-2 * scale, "Ehrenfest: (R x D'')_z != (R x (F1 - P_abs))_z + tau2");
    if (absorption)
        require(kick_max > 20.0 * worst, "Fixture: the sinks take too little momentum to test it");
    // M2/M = 1/2 here: the sloshing dipole makes the two torques differ by about (M2/M) |R x D''|.
    require(frame_gap > 0.1 * (cn->M2 / M) * scale, "The centre-of-mass correction is missing");
}

void orbit_torque_no_sinks() { orbit_torque_follows_the_cloud(false); }
void orbit_torque_with_sinks() { orbit_torque_follows_the_cloud(true); }

// Evolving orbit in the primary frame: the primary stays at the origin, the companion at R,
// and the separation follows the GW decay and the cloud's power as in the COM frame.
void orbit_evolves()
{
    test::ScratchDir dir("evolve");
    std::ofstream("fixture.toml") << "# primary-frame fixture\n";
    // Tight binary so the GW decay shows over a few periods; tiny cloud power (M_c small).
    const double R0 = 20.0, q = 1.0;
    auto cn = std::make_unique<CrankNicolsonModes>(401, 40.0, 0.5, 0.0, 2, kMu, 1e-6, q, 0.0, R0, false, false, 1000,
                                                   0.0, 2.0, "fixture.toml");
    cn->evolve_orbit = true;
    cn->orbit_ramp_periods = 0.0;
    cn->configure_primary_frame();
    const int steps = 200;
    start(*cn, 1e-4 * hydrogen_1s(*cn), steps); // a faint cloud: the decay is the vacuum one
    for (int s = 2; s <= steps + 1; ++s)
    {
        cn->step(s);
        require(cn->R1 == 0.0 && cn->R2 == cn->R, "The primary left the origin");
    }
    const double t = cn->t(steps + 1);
    // Vacuum circular inspiral: R^4 = R0^4 - (256/5) M1 M2 (M1 + M2) t.
    const double expected = std::pow(std::pow(R0, 4) - 256.0 / 5.0 * 1.0 * q * (1.0 + q) * t, 0.25);
    std::cout << "  R: " << R0 << " -> " << cn->R << " (vacuum " << expected << ")\n";
    require(cn->R < R0 - 1e-3, "The orbit did not evolve");
    require(std::abs(cn->R - expected) < 2e-2 * (R0 - expected), "The separation does not follow the GW decay");
    require(std::abs(cn->Omega - std::sqrt((1.0 + q) / std::pow(cn->R, 3))) < 1e-12, "Omega does not follow R");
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
    require(loads(base + "frame = \"primary\"\n[simulation]\nevolve_orbit = true\n"),
            "frame = primary rejected evolve_orbit");
    require(!loads(base + "frame = \"primary\"\n[simulation]\nevolve_orbit = true\n[self_gravity]\nenabled = true\n"),
            "Self-gravity accepted an evolving orbit");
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
                         std::pair{"orbit torque follows the cloud", &orbit_torque_no_sinks},
                         std::pair{"absorbed momentum follows the cloud", &orbit_torque_with_sinks},
                         std::pair{"orbit evolves", &orbit_evolves},
                         std::pair{"config validation", &config_validation});
}
