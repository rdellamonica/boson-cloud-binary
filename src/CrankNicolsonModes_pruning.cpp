/**
 * @file CrankNicolsonModes_pruning.cpp
 * @brief Adaptive selection of the evolved modes.
 */
#include "CrankNicolsonModes.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

namespace
{
/// An active mode is switched off only well below the switch-on tolerance, so
/// a mode near the threshold does not flip at every check.
constexpr double switch_off_fraction = 0.01;
} // namespace

double CrankNicolsonModes::block_norm2(const dcomplex *u) const
{
    // On a uniform grid the constant dr cancels in every share.
    if (uniform_grid)
        return Eigen::Map<const Eigen::VectorXcd>(u, Nr).squaredNorm();
    return radial_norm2(u, 0, Nr);
}

double CrankNicolsonModes::state_norm2(const Eigen::VectorXcd &state) const
{
    if (uniform_grid)
        return state.squaredNorm();
    double sum = 0.0;
    for (int j = 0; j < n_modes; ++j)
        sum += block_norm2(state.data() + static_cast<Eigen::Index>(j) * Nr);
    return sum;
}

int CrankNicolsonModes::active_mode_count() const
{
    return static_cast<int>(std::count(active_modes.begin(), active_modes.end(), 1));
}

std::vector<CrankNicolsonModes::SwaveSink> CrankNicolsonModes::unrestricted_sinks()
{
    // The sinks are the Galerkin restriction to the active modes: rebuild them on every
    // mode, keep a copy, and rebuild them on the active set.
    const std::vector<char> active = active_modes;
    std::fill(active_modes.begin(), active_modes.end(), 1);
    build_spherical_absorption();
    std::vector<SwaveSink> full;
    for (const SwaveSink *sink : active_sinks(psi.size()))
        full.push_back(*sink);
    active_modes = active;
    build_spherical_absorption();
    return full;
}

std::vector<double> CrankNicolsonModes::mode_drive(double horizon, const std::vector<SwaveSink> *sinks,
                                                   std::vector<std::vector<dcomplex>> *sink_drive) const
{
    // The amplitude each mode j receives from the active modes k != j over the
    // horizon, sum_k V_jk psi_k * min(horizon, 1/dE_jk), with the potential of
    // the last build_static_perturbation (same radial factors, phases and ramp).
    std::vector<dcomplex> phases(4 * l_max + 1);
    for (int m = -2 * l_max; m <= 2 * l_max; ++m)
        phases[m + 2 * l_max] = mu * (M1 + M2) * orbital_phase(m);

    // all_mode_pairs is grouped by row mode.
    std::vector<std::size_t> row_start(n_modes + 1, all_mode_pairs.size());
    for (std::size_t p = all_mode_pairs.size(); p-- > 0;)
        row_start[all_mode_pairs[p].row_mode] = p;
    for (int j = n_modes - 1; j >= 0; --j)
        row_start[j] = std::min(row_start[j], row_start[j + 1]);

    const double norm = state_norm2(psi);
    std::vector<double> drive(n_modes, 0.0);
    const std::size_t n_sinks = sinks && sink_drive ? sinks->size() : 0;
    if (sink_drive)
        sink_drive->assign(n_modes, std::vector<dcomplex>(n_sinks, 0.0));
    if (norm == 0.0)
        return drive;
    // The cloud's own potential couples the modes as well (sg_phi holds that of psi).
    const bool self_gravity = sg.enabled && sg_tables_ready;
    const double sg_scale = self_gravity ? mu * sg_ramp(t_i) : 0.0;

#pragma omp parallel for schedule(dynamic) if (n_modes >= 8)
    for (int j = 0; j < n_modes; ++j)
    {
        Eigen::VectorXcd Vpsi = Eigen::VectorXcd::Zero(Nr);
        for (std::size_t p = row_start[j]; p < row_start[j + 1]; ++p)
        {
            const auto &pair = all_mode_pairs[p];
            if (pair.col_mode == j || !active_modes[pair.col_mode])
                continue;
            const dcomplex phase = phases[pair.m_star + 2 * l_max];
            const double companion = (pair.m_star % 2 == 0 ? 1.0 : -1.0) * potential_ramp_factor;
            const dcomplex *psi_k = psi.data() + static_cast<Eigen::Index>(pair.col_mode) * Nr;
            const int l = modes[j].l, l1 = modes[pair.col_mode].l;
            const double centrifugal = std::abs(l * (l + 1.0) - l1 * (l1 + 1.0)) / (2.0 * mu);
            for (int i = 1; i < Nr - 1; ++i)
            {
                // The response to an off-resonant source saturates after a
                // time ~ 1/dE, with dE the local mismatch of the centrifugal
                // energies; within the horizon it grows linearly.
                const double mismatch = centrifugal / (r[i] * r[i]);
                const double time = mismatch * horizon > 1.0 ? 1.0 / mismatch : horizon;
                // V_jk(r) = phase * sum_l* weight * (F1 + parity * ramp * F2), as in V.
                double coupling = 0.0;
                for (const auto &term : pair.terms)
                    coupling += term.weight * (radial_f1[term.l_star * Nr + i] +
                                               companion * radial_f2[term.l_star * Nr + i]);
                dcomplex V = coupling * phase;
                if (self_gravity)
                    for (const auto &term : sg_all_pair_terms[p])
                    {
                        const dcomplex Phi = sg_phi[term.multipole][i];
                        V += (sg_scale * term.gaunt * term.sign) * (term.conjugate ? std::conj(Phi) : Phi);
                    }
                Vpsi[i] += time * V * psi_k[i];
            }
        }
        drive[j] = block_norm2(Vpsi.data()) / norm;
        if (sink_drive)
            for (std::size_t c = 0; c < n_sinks; ++c)
            {
                const SwaveSink &sink = (*sinks)[c];
                const Eigen::Index offset = static_cast<Eigen::Index>(j) * Nr + sink.first;
                (*sink_drive)[j][c] = sink.left().segment(offset, sink.count).dot(Vpsi.segment(sink.first, sink.count));
            }
    }
    return drive;
}

double CrankNicolsonModes::continuum_wave(int l, double E, const std::vector<double> &V0, std::vector<double> &phi) const
{
    // Regular solution of u'' = -g u with g = 2 mu (E - V_eff): by Numerov on a
    // uniform grid, by the three-point recurrence otherwise.
    phi.assign(Nr, 0.0);
    auto g = [&](int i) { return 2.0 * mu * (E - V0[i]) - l * (l + 1.0) / (r[i] * r[i]); };
    const double h2 = dr * dr / 12.0;
    phi[0] = 0.0;
    phi[1] = std::pow(uniform_grid ? dr : r[1] - r[0], l + 1);
    double g_prev = 0.0, g_cur = g(1);
    for (int i = 1; i < Nr - 2; ++i)
    {
        const double g_next = g(i + 1);
        if (uniform_grid)
            phi[i + 1] = (2.0 * phi[i] * (1.0 - 5.0 * h2 * g_cur) - phi[i - 1] * (1.0 + h2 * g_prev)) /
                         (1.0 + h2 * g_next);
        else
        {
            const double hm = r[i] - r[i - 1], hp = r[i + 1] - r[i];
            phi[i + 1] = phi[i] + hp * ((phi[i] - phi[i - 1]) / hm - 0.5 * (hm + hp) * g_cur * phi[i]);
        }
        g_prev = g_cur;
        g_cur = g_next;
        if (std::abs(phi[i + 1]) > 1e100)
            for (int s = 0; s <= i + 1; ++s)
                phi[s] *= 1e-100;
    }
    // Unit amplitude at infinity, from the WKB amplitude near the edge.
    const int e = Nr - 3;
    const double ge = g(e);
    if (!(ge > 0.0))
        return 0.0; // still classically forbidden inside the box
    const double ke = std::sqrt(ge), k_inf = std::sqrt(2.0 * mu * E);
    const double dphi = uniform_grid ? (phi[e + 1] - phi[e - 1]) / (2.0 * dr)
                                     : (phi[e + 1] - phi[e - 1]) / (r[e + 1] - r[e - 1]);
    const double amplitude = std::sqrt((phi[e] * phi[e] + dphi * dphi / ge) * ke / k_inf);
    return amplitude > 0.0 ? amplitude : 0.0;
}

std::vector<double> CrankNicolsonModes::mode_ionization_flux(bool binary, bool self_gravity, bool diagonal)
{
    std::vector<double> flux(n_modes, 0.0);
    const double norm = state_norm2(psi);
    if (norm == 0.0)
        return flux;

    // Sources: the active modes holding more than the tolerance, each at its
    // current frequency: the Rayleigh quotient of its row of H psi, or with @p diagonal of its own
    // block alone (without the other modes' couplings into it, which turn at other frequencies).
    const Eigen::VectorXcd Hpsi = diagonal ? Eigen::VectorXcd() : hamiltonian_times(psi);
    std::vector<double> omega(n_modes, 0.0), share(n_modes, 0.0);
    std::vector<char> source(n_modes, 0);
    for (int k = 0; k < n_modes; ++k)
    {
        const double nk = block_norm2(psi.data() + k * Nr);
        share[k] = nk / norm;
        if (!active_modes[k] || nk <= prune_tolerance * norm)
            continue;
        source[k] = 1;
        Eigen::VectorXcd Hk;
        if (diagonal)
        {
            Eigen::VectorXcd alone = Eigen::VectorXcd::Zero(psi.size());
            alone.segment(k * Nr, Nr) = psi.segment(k * Nr, Nr);
            Hk = hamiltonian_times(alone).segment(k * Nr, Nr);
        }
        else
            Hk = Hpsi.segment(k * Nr, Nr);
        // Rayleigh quotient in the grid's inner product.
        const dcomplex numerator =
            uniform_grid ? psi.segment(k * Nr, Nr).dot(Hk)
                         : psi.segment(k * Nr, Nr).cwiseProduct(node_weight.cast<dcomplex>()).dot(Hk);
        omega[k] = numerator.real() / nk;
    }

    // Monopole of the binary, the potential the ionized field moves in.
    std::vector<double> V0(Nr, 0.0);
    for (int i = 1; i < Nr - 1; ++i)
        V0[i] = -mu * (M1 + M2) * (radial_f1[i] + potential_ramp_factor * radial_f2[i]);

    std::vector<dcomplex> phases(4 * l_max + 1);
    for (int m = -2 * l_max; m <= 2 * l_max; ++m)
        phases[m + 2 * l_max] = mu * (M1 + M2) * orbital_phase(m);
    const double sense = counter ? -1.0 : 1.0;

#pragma omp parallel for schedule(dynamic) if (n_modes >= 8 && binary)
    for (int j = 0; j < (binary ? n_modes : 0); ++j)
    {
        const int l = modes[j].l;
        std::vector<double> phi;
        for (const auto &pair : all_mode_pairs)
        {
            const int k = pair.col_mode;
            if (pair.row_mode != j || k == j || !source[k])
                continue;
            // The coupling oscillates as exp(i m* theta): the source of mode j
            // has energy omega_k - s m* Omega, and radiates above zero.
            const double E = omega[k] - sense * pair.m_star * Omega;
            if (!(E > 0.0))
                continue;
            const double amplitude = continuum_wave(l, E, V0, phi);
            if (!(amplitude > 0.0))
                continue;

            // The pair's phase is constant along r and factors out of the overlap.
            const double companion = (pair.m_star % 2 == 0 ? 1.0 : -1.0) * potential_ramp_factor;
            dcomplex overlap = 0.0;
            for (int i = 1; i < Nr - 1; ++i)
            {
                double coupling = 0.0;
                for (const auto &term : pair.terms)
                    coupling += term.weight * (radial_f1[term.l_star * Nr + i] +
                                               companion * radial_f2[term.l_star * Nr + i]);
                overlap += (phi[i] * coupling * (uniform_grid ? 1.0 : node_weight(i))) * psi[k * Nr + i];
            }
            overlap *= phases[pair.m_star + 2 * l_max] * ((uniform_grid ? dr : 1.0) / amplitude);
            flux[j] += 4.0 * mu * mu / std::sqrt(2.0 * mu * E) * std::norm(overlap);
        }
    }

    if (self_gravity && sg.enabled && sg_tables_ready)
        add_self_gravity_ionization_flux(omega, share, V0, flux);
    return flux;
}

void CrankNicolsonModes::add_self_gravity_ionization_flux(const std::vector<double> &omega,
                                                         const std::vector<double> &share,
                                                         const std::vector<double> &V0, std::vector<double> &flux)
{
    // The cloud's potential radiates through its cross terms: the part of W from conj(U_a) U_b turns
    // at omega_b - omega_a, so acting on mode k it drives mode j at E = omega_k + omega_b - omega_a
    // (the gravitational Auger channels, e.g. 322 + 322 -> 211 + an outgoing l = 3 wave). Sources are
    // the modes holding more than sg_flux_source_share of the norm. W^ab = (W[X] - i W[Y]) / 2 with
    // X = Phi[a + b] - Phi[a] - Phi[b] and Y = Phi[a + i b] - Phi[a] - Phi[b], each the potential of a
    // real density, so the stored M >= 0 multipoles give the M < 0 ones by conjugation.
    std::vector<int> big;
    for (int k = 0; k < n_modes; ++k)
        if (active_modes[k] && share[k] > sg_flux_source_share)
            big.push_back(k);
    if (big.size() < 2)
        return;

    // sg_compute_potential overwrites the evolution's potential and diagnostics: keep them.
    const std::vector<Eigen::VectorXcd> phi_kept = sg_phi;
    const double energy_kept = sg_energy;
    const dcomplex dipole_kept = sg_dipole, accretion_kept = sg_accretion;

    const auto potential_of = [&](const Eigen::VectorXcd &state) {
        sg_compute_potential(state);
        return sg_phi;
    };
    const auto only = [&](int a, dcomplex ca, int b, dcomplex cb) {
        Eigen::VectorXcd state = Eigen::VectorXcd::Zero(psi.size());
        state.segment(static_cast<Eigen::Index>(a) * Nr, Nr) = ca * psi.segment(static_cast<Eigen::Index>(a) * Nr, Nr);
        if (b >= 0)
            state.segment(static_cast<Eigen::Index>(b) * Nr, Nr) += cb * psi.segment(static_cast<Eigen::Index>(b) * Nr, Nr);
        return state;
    };
    std::vector<std::vector<Eigen::VectorXcd>> single(big.size());
    for (std::size_t s = 0; s < big.size(); ++s)
        single[s] = potential_of(only(big[s], 1.0, -1, 0.0));

    const double scale = mu * sg_ramp(t_i);
    for (std::size_t sa = 0; sa < big.size(); ++sa)
        for (std::size_t sb = 0; sb < big.size(); ++sb)
        {
            if (sa == sb)
                continue; // a static potential: sources at omega_k < 0
            const int a = big[sa], b = big[sb];
            const double shift = omega[b] - omega[a];
            bool radiates = false;
            for (const int k : big)
                radiates = radiates || omega[k] + shift > 0.0;
            if (!radiates)
                continue;
            std::vector<Eigen::VectorXcd> X = potential_of(only(a, 1.0, b, 1.0));
            std::vector<Eigen::VectorXcd> Y = potential_of(only(a, 1.0, b, I));
            for (std::size_t m = 0; m < X.size(); ++m)
            {
                X[m] -= single[sa][m] + single[sb][m];
                Y[m] -= single[sa][m] + single[sb][m];
            }
#pragma omp parallel for schedule(dynamic) if (n_modes >= 8)
            for (int j = 0; j < n_modes; ++j)
            {
                std::vector<double> phi;
                std::vector<dcomplex> S(Nr, 0.0);
                for (const int k : big)
                {
                    const double E = omega[k] + shift;
                    const int q = all_pair_index[j * n_modes + k];
                    if (!(E > 0.0) || q < 0 || sg_all_pair_terms[static_cast<std::size_t>(q)].empty())
                        continue;
                    std::fill(S.begin(), S.end(), dcomplex(0.0));
                    double peak = 0.0;
                    for (int i = 1; i < Nr - 1; ++i)
                    {
                        dcomplex W = 0.0;
                        for (const auto &term : sg_all_pair_terms[static_cast<std::size_t>(q)])
                        {
                            const dcomplex x = X[term.multipole][i], y = Y[term.multipole][i];
                            const dcomplex cx = term.conjugate ? std::conj(x) : x, cy = term.conjugate ? std::conj(y) : y;
                            W += (0.5 * scale * term.gaunt * term.sign) * (cx - I * cy);
                        }
                        S[i] = W * psi[static_cast<Eigen::Index>(k) * Nr + i];
                        peak = std::max(peak, std::abs(S[i]));
                    }
                    if (peak == 0.0)
                        continue;
                    const double amplitude = continuum_wave(modes[j].l, E, V0, phi);
                    if (!(amplitude > 0.0))
                        continue;
                    dcomplex overlap = 0.0;
                    for (int i = 1; i < Nr - 1; ++i)
                        overlap += (phi[i] * (uniform_grid ? 1.0 : node_weight(i))) * S[i];
                    overlap *= (uniform_grid ? dr : 1.0) / amplitude;
                    flux[j] += 4.0 * mu * mu / std::sqrt(2.0 * mu * E) * std::norm(overlap);
                }
            }
        }

    sg_phi = phi_kept;
    sg_energy = energy_kept;
    sg_dipole = dipole_kept;
    sg_accretion = accretion_kept;
}

bool CrankNicolsonModes::update_active_modes(double horizon, bool from_scratch)
{
    const double norm = state_norm2(psi);
    if (!pruning_enabled() || norm == 0.0)
        return false;

    const std::vector<char> before = active_modes;
    // From scratch, every mode is a candidate: the active set is the modes that
    // hold the state plus the ones they drive.
    if (from_scratch)
        for (int j = 0; j < n_modes; ++j)
            active_modes[j] = block_norm2(psi.data() + j * Nr) > prune_tolerance * norm;

    // A mode two couplings away from the state is not driven until the mode in
    // between is populated; it is switched on at a later check, when it has only
    // reached a share of order tolerance^2.
    // Each mode's share of the ionization flux driven by the active modes,
    // and, once run() has set the extraction radius, of the flux measured
    // through r_ex.
    const double flux_tol = prune_flux_tolerance;
    // The cloud's potential of the current state, for its share of the drive.
    if (sg.enabled && sg_tables_ready)
        sg_compute_potential(psi);
    // Horizon relevance (prune_horizon_tolerance): each mode's contribution to every sink's
    // amplitude, its own (active) or the driven one (inactive).
    const bool use_horizon = prune_horizon_tolerance > 0.0 && sink_active;
    const double horizon_time = horizon;
    std::vector<std::vector<dcomplex>> sink_drive;
    const std::vector<SwaveSink> sinks = use_horizon ? unrestricted_sinks() : std::vector<SwaveSink>();
    const std::vector<double> drive = mode_drive(horizon_time, use_horizon ? &sinks : nullptr,
                                                 use_horizon ? &sink_drive : nullptr);
    std::vector<double> horizon_relevance(n_modes, 0.0);
    if (use_horizon)
    {
        const std::size_t ns = sinks.size();
        std::vector<std::vector<dcomplex>> part(n_modes, std::vector<dcomplex>(ns, 0.0));
        std::vector<dcomplex> A(ns, 0.0);
        for (int j = 0; j < n_modes; ++j)
            for (std::size_t c = 0; c < ns; ++c)
            {
                const SwaveSink &sink = sinks[c];
                const Eigen::Index offset = static_cast<Eigen::Index>(j) * Nr + sink.first;
                part[j][c] = active_modes[j] ? sink.left().segment(offset, sink.count).dot(psi.segment(offset, sink.count))
                                             : sink_drive[j][c];
                if (active_modes[j])
                    A[c] += part[j][c];
            }
        double total = 0.0;
        for (std::size_t c = 0; c < ns; ++c)
            total += std::abs(sinks[c].strength) * std::norm(A[c]);
        if (total > 0.0)
            for (int j = 0; j < n_modes; ++j)
                for (std::size_t c = 0; c < ns; ++c)
                {
                    const double a = std::abs(part[j][c]);
                    const double change = std::abs(sinks[c].strength) * (a * a + 2.0 * std::abs(A[c]) * a);
                    horizon_relevance[j] = std::max(horizon_relevance[j], change / total);
                }
    }
    std::vector<double> flux_share(n_modes, 0.0);
    if (flux_tol > 0.0)
    {
        const std::vector<double> predicted = mode_ionization_flux();
        double total = 0.0;
        for (double f : predicted)
            total += f;
        if (total > 0.0)
            for (int j = 0; j < n_modes; ++j)
                flux_share[j] = predicted[j] / total;
        if (idx_ex >= 1 && idx_ex < Nr - 1)
        {
            const std::vector<double> measured = get_flux(psi);
            double sum = 0.0;
            for (double f : measured)
                sum += std::abs(f);
            if (sum > 0.0)
                for (int j = 0; j < n_modes; ++j)
                    flux_share[j] = std::max(flux_share[j], std::abs(measured[j]) / sum);
        }
    }
    for (int j = 0; j < n_modes; ++j)
    {
        const double relevance = std::max(block_norm2(psi.data() + j * Nr) / norm, drive[j]);
        const double flux_relevance = flux_tol > 0.0 ? flux_share[j] / flux_tol : 0.0;
        const double horizon_rel = use_horizon ? horizon_relevance[j] / prune_horizon_tolerance : 0.0;
        if (!active_modes[j] && (relevance > prune_tolerance || flux_relevance > 1.0 || horizon_rel > 1.0))
            active_modes[j] = 1;
        else if (active_modes[j] && relevance < switch_off_fraction * prune_tolerance &&
                 flux_relevance < switch_off_fraction && horizon_rel < switch_off_fraction)
            active_modes[j] = 0;
    }

    // Inactive modes are held at exactly zero.
    double dropped = 0.0;
    for (int j = 0; j < n_modes; ++j)
        if (!active_modes[j])
        {
            dropped += block_norm2(psi.data() + j * Nr);
            if (idx_ex > 0 && modes[j].m != 0)
                Lz_budget.pruned += modes[j].m * radial_norm2(psi.data() + j * Nr, 0, idx_ex);
            psi.segment(j * Nr, Nr).setZero();
        }
    pruned_mass_total += mu * (uniform_grid ? dr : 1.0) * dropped;

    if (active_modes == before)
        return false;
    std::cout << "\nActive modes: " << active_mode_count() << "/" << n_modes << " at t = " << t_i
              << " (pruned mass so far " << pruned_mass_total << ")" << std::endl;
    return true;
}

void CrankNicolsonModes::write_active_modes(int step_id)
{
    if (!active_modes_file.is_open())
        return;
    active_modes_file << step_id << ' ' << std::scientific << std::setprecision(12) << t_i << ' '
                      << active_mode_count();
    for (const char active : active_modes)
        active_modes_file << ' ' << static_cast<int>(active);
    active_modes_file << std::endl; // flushed: changes are rare
}

void CrankNicolsonModes::apply_active_set()
{
    build_active_operator();
    // H(t_i) on the new pattern; Omega is part of the evolved state, so keep it.
    const double current_Omega = Omega;
    build_time_dependent_perturbation(t_i);
    Omega = current_Omega;
    sg_apply_active_set();
}
