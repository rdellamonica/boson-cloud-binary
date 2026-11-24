/**
 * @file CrankNicolsonModes_extraction.cpp
 * @brief Diagnostics: fluxes at the extraction radius, energies, norms and binary power.
 */
#include "CrankNicolsonModes.hpp"
#include <algorithm>
#include <vector>

double CrankNicolsonModes::restricted_expectation(
    const Eigen::VectorXcd &psi,
    const Eigen::VectorXcd &Apsi,
    int i_cut) const
{
    dcomplex result = 0.0;

    // Inactive modes are zero and add nothing.
    for (const int mode_idx : active_list)
    {
        const int offset = mode_idx * Nr;

        if (uniform_grid)
            for (int i = 0; i <= i_cut; ++i)
            {
                const int k = offset + i;
                result += std::conj(psi[k]) * Apsi[k];
            }
        else
            for (int i = 0; i <= i_cut; ++i)
            {
                const int k = offset + i;
                result += node_weight(i) * (std::conj(psi[k]) * Apsi[k]);
            }
    }

    return result.real() * (uniform_grid ? dr : 1.0);
}

void CrankNicolsonModes::binary_power_terms(const Eigen::VectorXcd &psi, const Eigen::VectorXcd *dpsi_dt,
                                            double &power, double &dV) const
{
    // dVdt = V * i s m_* Omega pair by pair, with m_* = m_col - m_row, and
    // Omega as in the last update of V.
    const dcomplex rotation = (counter ? -1.0 : 1.0) * I * potential_state.Omega;
    const int blocks = static_cast<int>(active_list.size());
    const std::size_t inner = Nr - 2;
    const int last = std::min(idx_ex, Nr - 2);
    // Per-block sums, added in a fixed order so that results (and checkpoints)
    // do not depend on the thread schedule.
    std::vector<double> power_sums(blocks, 0.0), dV_sums(blocks, 0.0);
#pragma omp parallel for schedule(dynamic) if (blocks >= 8)
    for (int b = 0; b < blocks; ++b)
    {
        const int j = active_list[b];
        const dcomplex *psi_j = psi.data() + static_cast<Eigen::Index>(j) * Nr;
        const dcomplex *dpsi_j = dpsi_dt ? dpsi_dt->data() + static_cast<Eigen::Index>(j) * Nr : nullptr;
        for (std::size_t p = row_pair_start[j]; p < row_pair_start[j + 1]; ++p)
        {
            const dcomplex *psi_k = psi.data() + static_cast<Eigen::Index>(mode_pairs[p].col_mode) * Nr;
            const double *c = coupling_eff.data() + p * inner - 1;
            const double *weight = uniform_grid ? nullptr : node_weight.data();
            // <psi_j| V_p psi_k> and <dpsi_j| V_p psi_k> inside r_ex.
            dcomplex psi_V = 0.0, dpsi_V = 0.0;
            for (int i = 1; i <= last; ++i)
            {
                const dcomplex value = (weight ? c[i] * weight[i] : c[i]) * psi_k[i];
                psi_V += std::conj(psi_j[i]) * value;
                if (dpsi_j)
                    dpsi_V += std::conj(dpsi_j[i]) * value;
            }
            power_sums[b] += (rotation * static_cast<double>(mode_pairs[p].m_star) * pair_phase[p] * psi_V).real();
            dV_sums[b] += (pair_phase[p] * dpsi_V).real();
        }
    }
    double power_sum = 0.0, dV_sum = 0.0;
    for (int b = 0; b < blocks; ++b)
    {
        power_sum += power_sums[b];
        dV_sum += dV_sums[b];
    }
    const double measure = uniform_grid ? dr : 1.0; // the weights are already in the sums
    power = power_sum * measure;
    dV = dV_sum * measure;
}

std::vector<double> CrankNicolsonModes::get_flux(const Eigen::VectorXcd &psi)
{
    std::vector<double> fluxes(n_modes, 0.0);

#pragma omp parallel for schedule(static) if (n_modes >= 8 && Nr >= 128)
    for (int i = 0; i < n_modes; i++)
    {
        const dcomplex dU_dr = radial_derivative(psi.data() + i * Nr, idx_ex) - psi[idx_ex + i * Nr] / r[idx_ex];

        fluxes[i] = (std::conj(psi[idx_ex + i * Nr]) * dU_dr).imag();
    }

    return fluxes;
}

std::vector<double> CrankNicolsonModes::get_energy_flux(const Eigen::VectorXcd &psi, const Eigen::VectorXcd &dpsi_dt)
{
    std::vector<double> fluxes(n_modes, 0.0);

#pragma omp parallel for schedule(static) if (n_modes >= 8 && Nr >= 128)
    for (int i = 0; i < n_modes; i++)
    {
        const dcomplex dU_dr = radial_derivative(psi.data() + i * Nr, idx_ex) - psi[idx_ex + i * Nr] / r[idx_ex];

        const dcomplex dU_dt = dpsi_dt[idx_ex + i * Nr];

        fluxes[i] = (std::conj(dU_dt) * dU_dr).real() / mu;
    }

    return fluxes;
}

double CrankNicolsonModes::get_binary_power(const Eigen::VectorXcd &psi)
{
    double power = 0.0, dV = 0.0;
    binary_power_terms(psi, nullptr, power, dV);
    return power;
}

double CrankNicolsonModes::get_dVexpectation_dt(const Eigen::VectorXcd &psi, const Eigen::VectorXcd &dpsi_dt)
{
    double power = 0.0, dV = 0.0;
    binary_power_terms(psi, &dpsi_dt, power, dV);
    return dV;
}

std::vector<double> CrankNicolsonModes::get_norms(const Eigen::VectorXcd &psi)
{
    std::vector<double> norms(n_modes);

#pragma omp parallel for schedule(static) if (n_modes >= 8 && Nr >= 128)
    for (int i = 0; i < n_modes; i++)
    {
        const int off = i * Nr;
        norms[i] = radial_norm2(psi.data() + off, 0, idx_ex);
    }

    return norms;
}

double CrankNicolsonModes::get_energy(const Eigen::VectorXcd &psi)
{
    return restricted_expectation(psi, hamiltonian_times(psi), idx_ex);
}

std::vector<double> CrankNicolsonModes::get_energy_per_mode(const Eigen::VectorXcd &psi)
{
    return energy_per_mode(psi, hamiltonian_times(psi));
}

std::vector<double> CrankNicolsonModes::energy_per_mode(const Eigen::VectorXcd &psi, const Eigen::VectorXcd &Hpsi) const
{
    std::vector<double> Ej(n_modes, 0.0);

#pragma omp parallel for schedule(static) if (n_modes >= 8 && Nr >= 128)
    for (int j = 0; j < n_modes; ++j)
    {
        if (!active_modes[j])
            continue; // held at zero
        const int off = j * Nr;

        auto psi_j = psi.segment(off, idx_ex);
        auto y_j = Hpsi.segment(off, idx_ex);

        if (uniform_grid)
        {
            const dcomplex E_j = psi_j.dot(y_j);
            Ej[j] = E_j.real() * dr;
            continue;
        }
        Ej[j] = psi_j.cwiseProduct(node_weight.head(idx_ex).cast<dcomplex>()).dot(y_j).real();
    }
    return Ej;
}

double CrankNicolsonModes::step_binary_power(const Eigen::VectorXcd &psi_old, double theta_shift) const
{
    // Same sum as binary_power_terms, on the pre-step state and at the step's midpoint angle.
    // The CN step with H(t_n+1) conserves <H(t_n+1)>, so its energy change is
    // <psi_n|V(t_n+1) - V(t_n)|psi_n>. Evaluating dV/dt on the post-step state at t_n+1 instead
    // biases the power by about (1/2) Omega^2 dt <d^2V/dtheta^2>, which for a cloud held by a
    // hole off the COM is a steady positive offset of first order in dt.
    const dcomplex rotation = (counter ? -1.0 : 1.0) * I * potential_state.Omega;
    const std::size_t inner = Nr - 2;
    const int last = std::min(idx_ex, Nr - 2);
    const int blocks = static_cast<int>(active_list.size());
    std::vector<double> sums(blocks, 0.0);
#pragma omp parallel for schedule(dynamic) if (blocks >= 8)
    for (int b = 0; b < blocks; ++b)
    {
        const int j = active_list[b];
        const dcomplex *psi_j = psi_old.data() + static_cast<Eigen::Index>(j) * Nr;
        for (std::size_t p = row_pair_start[j]; p < row_pair_start[j + 1]; ++p)
        {
            const dcomplex *psi_k = psi_old.data() + static_cast<Eigen::Index>(mode_pairs[p].col_mode) * Nr;
            const double *c = coupling_eff.data() + p * inner - 1;
            const double *weight = uniform_grid ? nullptr : node_weight.data();
            dcomplex psi_V = 0.0;
            for (int i = 1; i <= last; ++i)
                psi_V += std::conj(psi_j[i]) * ((weight ? c[i] * weight[i] : c[i]) * psi_k[i]);
            const double m_star = static_cast<double>(mode_pairs[p].m_star);
            sums[b] += (rotation * m_star * pair_phase[p] * std::exp(I * m_star * theta_shift) * psi_V).real();
        }
    }
    double total = 0.0;
    for (int b = 0; b < blocks; ++b)
        total += sums[b];
    return total * (uniform_grid ? dr : 1.0);
}

void CrankNicolsonModes::cloud_moment(const Eigen::VectorXcd &psi, int n, double theta_shift, double &radial,
                                      double &tangential) const
{
    // The companion's L = 1 term is -mu M2 r (R^.r^) / R^2: its angular factor, summed with the pair
    // phases, is -R^.r^ for every pair. With r^n as the radial profile the sum is -R^.<r^ r^n>, and
    // its derivative in the companion's angle (i m_* on each phase) is -t^.<r^ r^n>.
    const int last = std::min(idx_ex, Nr - 2);
    const double strength = potential_state.strength;
    const int blocks = static_cast<int>(active_list.size());
    std::vector<double> sums_r(blocks, 0.0), sums_t(blocks, 0.0);
#pragma omp parallel for schedule(dynamic) if (blocks >= 8)
    for (int b = 0; b < blocks; ++b)
    {
        const int j = active_list[b];
        const dcomplex *psi_j = psi.data() + static_cast<Eigen::Index>(j) * Nr;
        for (std::size_t p = row_pair_start[j]; p < row_pair_start[j + 1]; ++p)
        {
            double weight = 0.0;
            for (const auto &term : mode_pairs[p].terms)
                if (term.l_star == 1)
                    weight += term.weight;
            if (weight == 0.0)
                continue;
            const dcomplex *psi_k = psi.data() + static_cast<Eigen::Index>(mode_pairs[p].col_mode) * Nr;
            dcomplex moment = 0.0;
            for (int i = 1; i <= last; ++i)
            {
                const double profile = std::pow(r[i], n) * (uniform_grid ? 1.0 : node_weight[i]);
                moment += std::conj(psi_j[i]) * (profile * psi_k[i]);
            }
            const double m_star = static_cast<double>(mode_pairs[p].m_star);
            const double parity = mode_pairs[p].m_star % 2 == 0 ? 1.0 : -1.0;
            // pair_phase = strength exp(i m_* theta); the companion sits at theta + pi (parity).
            const dcomplex angular =
                parity * weight * (pair_phase[p] / strength) * std::exp(I * m_star * theta_shift) * moment;
            sums_r[b] += angular.real();
            sums_t[b] += (I * m_star * angular).real();
        }
    }
    double total_r = 0.0, total_t = 0.0;
    for (int b = 0; b < blocks; ++b)
    {
        total_r += sums_r[b];
        total_t += sums_t[b];
    }
    const double measure = uniform_grid ? dr : 1.0;
    radial = -mu * total_r * measure;
    tangential = -mu * total_t * measure;
}

namespace
{
/// Pair sums of the dipole operator between two states: S_R = -<a|R^.r|b>, S_t = -<a|t^.r|b>.
struct DipoleForm
{
    dcomplex radial = 0.0, tangential = 0.0;
};
} // namespace

void CrankNicolsonModes::absorbed_momentum_rate(const Eigen::VectorXcd &psi, double &radial, double &tangential) const
{
    sink_vector_rates(psi, true, radial, tangential);
}

void CrankNicolsonModes::absorbed_dipole_rate(const Eigen::VectorXcd &psi, double &radial, double &tangential) const
{
    sink_vector_rates(psi, false, radial, tangential);
}

void CrankNicolsonModes::sink_vector_rates(const Eigen::VectorXcd &psi, bool momentum, double &radial,
                                           double &tangential) const
{
    radial = tangential = 0.0;
    if (!sink_active || psi.size() != static_cast<Eigen::Index>(Nr) * n_modes)
        return;
    const int last = std::min(idx_ex, Nr - 2);
    const double strength = potential_state.strength;
    // Same angular sums as cloud_moment(), between two different states.
    const auto form = [&](const Eigen::VectorXcd &a, const Eigen::VectorXcd &b) {
        DipoleForm result;
        for (const int j : active_list)
            for (std::size_t p = row_pair_start[j]; p < row_pair_start[j + 1]; ++p)
            {
                double weight = 0.0;
                for (const auto &term : mode_pairs[p].terms)
                    if (term.l_star == 1)
                        weight += term.weight;
                if (weight == 0.0)
                    continue;
                const dcomplex *a_j = a.data() + static_cast<Eigen::Index>(j) * Nr;
                const dcomplex *b_k = b.data() + static_cast<Eigen::Index>(mode_pairs[p].col_mode) * Nr;
                dcomplex moment = 0.0;
                for (int i = 1; i <= last; ++i)
                    moment += std::conj(a_j[i]) * ((uniform_grid ? r[i] : r[i] * node_weight[i]) * b_k[i]);
                const double parity = mode_pairs[p].m_star % 2 == 0 ? 1.0 : -1.0;
                const dcomplex angular = parity * weight * (pair_phase[p] / strength) * moment;
                result.radial += angular;
                result.tangential += I * static_cast<double>(mode_pairs[p].m_star) * angular;
            }
        const double measure = uniform_grid ? dr : 1.0;
        result.radial *= measure;
        result.tangential *= measure;
        return result;
    };
    const Eigen::VectorXcd H0psi = momentum ? Eigen::VectorXcd(H0 * psi) : Eigen::VectorXcd();
    for (const SwaveSink *sink : active_sinks(psi.size()))
    {
        const dcomplex coefficient = sink->strength * sink_dot(*sink, psi); // Gamma psi = coefficient v
        if (coefficient == 0.0)
            continue;
        if (!momentum)
        {
            // mu <psi|n.r|v> = -mu S_n(psi, v).
            const DipoleForm d = form(psi, sink->v);
            radial += (coefficient * (-mu * d.radial)).real();
            tangential += (coefficient * (-mu * d.tangential)).real();
            continue;
        }
        const Eigen::VectorXcd H0v = H0 * sink->v;
        const DipoleForm left = form(H0psi, sink->v), right = form(psi, H0v);
        // <psi|p_n v> = i mu (<H0 psi|n.r|v> - <psi|n.r|H0 v>) = -i mu (S_n(H0 psi, v) - S_n(psi, H0 v)).
        const dcomplex p_R = -I * mu * (left.radial - right.radial);
        const dcomplex p_t = -I * mu * (left.tangential - right.tangential);
        radial += (coefficient * p_R).real();
        tangential += (coefficient * p_t).real();
    }
}

double CrankNicolsonModes::binary_torque(const Eigen::VectorXcd &psi) const
{
    // step_binary_power without Omega_z: sum of Re(i m_* <psi_j|V_p psi_k>) inside r_ex.
    const std::size_t inner = Nr - 2;
    const int last = std::min(idx_ex, Nr - 2);
    const int blocks = static_cast<int>(active_list.size());
    std::vector<double> sums(blocks, 0.0);
#pragma omp parallel for schedule(dynamic) if (blocks >= 8)
    for (int b = 0; b < blocks; ++b)
    {
        const int j = active_list[b];
        const dcomplex *psi_j = psi.data() + static_cast<Eigen::Index>(j) * Nr;
        for (std::size_t p = row_pair_start[j]; p < row_pair_start[j + 1]; ++p)
        {
            const dcomplex *psi_k = psi.data() + static_cast<Eigen::Index>(mode_pairs[p].col_mode) * Nr;
            const double *c = coupling_eff.data() + p * inner - 1;
            const double *weight = uniform_grid ? nullptr : node_weight.data();
            dcomplex psi_V = 0.0;
            for (int i = 1; i <= last; ++i)
                psi_V += std::conj(psi_j[i]) * ((weight ? c[i] * weight[i] : c[i]) * psi_k[i]);
            sums[b] += (I * static_cast<double>(mode_pairs[p].m_star) * pair_phase[p] * psi_V).real();
        }
    }
    double total = 0.0;
    for (int b = 0; b < blocks; ++b)
        total += sums[b];
    return total * (uniform_grid ? dr : 1.0);
}

double CrankNicolsonModes::primary_frame_orbit_torque(const Eigen::VectorXcd &psi) const
{
    // The companion's weight multiplies its potential and the fictitious field alike.
    const double a1 = potential_state.ramp * M2 / (R2 * R2);
    double radial = 0.0, dipole_t = 0.0, pull_t = 0.0;
    cloud_moment(psi, 1, 0.0, radial, dipole_t);
    cloud_moment(psi, -2, 0.0, radial, pull_t);
    const double tau2 = binary_torque(psi) - a1 * dipole_t; // companion only
    const double R_cross_F1 = -M1 * R2 * pull_t;            // (R x F1)_z, F1 = -M1 mu <r^/r^2>
    return (M1 * tau2 - M2 * R_cross_F1) / (M1 + M2);
}

double CrankNicolsonModes::cloud_Lz(const Eigen::VectorXcd &state) const
{
    double total = 0.0;
    if (idx_ex <= 0)
        return total;
    for (int j = 0; j < n_modes; ++j)
        if (modes[j].m != 0)
            total += modes[j].m * radial_norm2(state.data() + static_cast<Eigen::Index>(j) * Nr, 0, idx_ex);
    return total;
}

void CrankNicolsonModes::accumulate_Lz_step(const Eigen::VectorXcd &mid)
{
    // Nodes 0..K are the cloud (as in get_norms); the link K -> K+1 is the flux through r_ex.
    const int K = idx_ex - 1;
    if (K < 1 || K + 1 >= Nr)
        return;
    Eigen::VectorXcd Hmid;
    apply_hamiltonian(mid, Hmid, false);
    Eigen::VectorXcd Gmid;
    if (sink_active)
        Gmid = apply_sink(mid);
    // w_K h_K,K+1 = w_K+1 h_K+1,K: H0 is self-adjoint in the node-weighted product, so the
    // kinetic part of Im<u|H0 u> over nodes <= K telescopes to this single link.
    const double link_weight = uniform_grid ? dr * h0_offdiagonal : node_weight(K) * h0_upper[K];

    double ionized = 0.0, torque = 0.0, absorbed = 0.0, damped = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : ionized, torque, absorbed, damped) if (n_modes >= 8 && Nr >= 128)
    for (int j = 0; j < n_modes; ++j)
    {
        if (modes[j].m == 0 || !active_modes[j])
            continue;
        const Eigen::Index off = static_cast<Eigen::Index>(j) * Nr;
        const dcomplex *u = mid.data() + off;
        const dcomplex *h = Hmid.data() + off;
        double total = 0.0, cap_part = 0.0, sink_part = 0.0;
        for (int i = 0; i <= K; ++i)
        {
            const double w = node_weight(i);
            total += w * (std::conj(u[i]) * h[i]).imag();
            if (cap)
                cap_part += w * std::norm(u[i]) * cap_diagonal[off + i].imag();
            if (sink_active)
                sink_part += w * (std::conj(u[i]) * Gmid[off + i]).real();
        }
        const double link = 2.0 * (link_weight * std::conj(u[K]) * u[K + 1]).imag();
        const double m = modes[j].m;
        // dN_j/dt = 2 total - sink_part, with 2 total = coupling + link + 2 cap_part.
        ionized += -m * link;
        damped += -m * 2.0 * cap_part;
        absorbed += m * sink_part;
        torque += m * (2.0 * total - link - 2.0 * cap_part);
    }
    Lz_budget.ionized += ionized * dt;
    Lz_budget.torque += torque * dt;
    Lz_budget.absorbed += absorbed * dt;
    Lz_budget.damped += damped * dt;
}
