#pragma once

#include <Eigen/Dense>
#include <vector>
#include <numeric>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <complex>

using Vector = Eigen::VectorXd; // singular values: always real
template <typename T> using MatrixT = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
using Matrix = MatrixT<double>;

// ============================================================
//  Internal types
// ============================================================
struct NoiseEstimate { double sigma2; int P; };
template <typename T> struct DiscardResult { MatrixT<T> U; Vector s; MatrixT<T> V; int P; };
template <typename T> struct DenoiseResult { MatrixT<T> X; double sigma2; std::vector<int> P; };

// Noise-estimation criterion
//   Symmetric  : estimate_noise() below (default)
//   UpperBound : estimate_noise_upper_bound(), MP upper-bound criterion of
//                Olesen et al. 2022 (Magn Reson Med, doi:10.1002/mrm.29478)
enum class NoiseEstimator : int { Symmetric = 0, UpperBound = 1 };

// ============================================================
//  estimate_noise
//
//  Symmetric MP-PCA noise estimator: width/mean crossing criterion of
//  Veraart et al. 2016 (NeuroImage, Eqs. 10-11), with the p-reduced width
//  following Cordero-Grande et al. 2019 (NeuroImage, Eq. 19) and the
//  p-reduced mean of Olesen et al. 2022 (Eq. 4), i.e. symmetric in M and N.
//
//  Combines two independent sigma² estimates at each candidate rank p:
//    sigmasq_1[p]: energy-based — tail variance / remaining degrees of freedom
//    sigmasq_2[p]: width-based  — eigenvalue span / theoretical MP bulk width
//
//  The threshold t is the first p where the width-implied sigma² drops below
//  the energy-implied sigma². Requiring both estimators to agree simultaneously
//  makes the threshold more robust than the energy criterion alone, particularly
//  when signal and noise eigenvalues overlap near the MP spectral edge.
//
//  Parameters
//  ----------
//  s : singular values (descending), length r = min(M, N)
//  M : rows of the unfolded matrix
//  N : cols of the unfolded matrix (N >= M assumed; symmetric if not)
// ============================================================
inline NoiseEstimate estimate_noise(const Vector& s, int M, int N)
{
    const int r  = (int)s.size();       // = min(M, N)
    const int Mp = r;
    const int Np = (M > N) ? M : N;    // max(M, N)

    // Energy estimator (sigmasq_1)
    // sigmasq_1[p] = sum(s²[p:]) / ((Mp-p) * (Np-p))
    // Iterate from the tail, accumulating the suffix sum.
    std::vector<double> sigmasq_1(Mp);
    {
        double tail = 0.0;
        for (int k = Mp - 1; k >= 0; --k) tail += s(k) * s(k);
        for (int p = 0; p < Mp; ++p)
        {
            sigmasq_1[p] = tail / ((double)(Mp - p) * (double)(Np - p));
            tail -= s(p) * s(p);
        }
    }

    // Width estimator (sigmasq_2)
    // sigmasq_2[p] = (s²[p] - s²[Mp-1]) / (4 * sqrt((Np-p) * (Mp-p)))
    // Theoretical MP bulk width = 4 * sigma² * sqrt((Np-p) * (Mp-p)).
    // Defined for p in [0, Mp-2] only (need at least one bulk eigenvalue).
    const double last_val2 = s(Mp - 1) * s(Mp - 1);

    // Find crossover
    // t = first p in [0, Mp-2] where sigmasq_2[p] < sigmasq_1[p].
    int t = Mp - 2;  // fallback: use near-last component
    for (int p = 0; p < Mp - 1; ++p)
    {
        const double range_mp    = 4.0 * std::sqrt((double)(Np - p) * (double)(Mp - p));
        const double sigmasq_2_p = (s(p) * s(p) - last_val2) / range_mp;
        if (sigmasq_2_p < sigmasq_1[p])
        {
            t = p;
            break;
        }
    }

    double sigma2 = sigmasq_1[t];

    // Guard: degenerate patch (e.g. rank-deficient / numerical zero).
    // Treat as "everything is signal" (P = Mp, sigma2 = 0 -> patch untouched),
    // as estimate_noise_upper_bound() does. Returning P = 0 here inflated the
    // joint sigma2 estimate and zeroed whole patches (black patches).
    if (sigma2 <= 0.0 || !std::isfinite(sigma2))
        return { 0.0, Mp };

    return { sigma2, t };
}

// ============================================================
//  estimate_noise_upper_bound  (optional)
//
//  MP upper-bound criterion of Olesen et al. 2022 (Sec. 2):
//    sigma2[p] = sum(s²[p:]) / ((M-p) * (N-p))
//    P = first p with s²[p] < sigma2[p] * (sqrt(M) + sqrt(N))²
//  i.e. the upper bound lambda_+ of the unmodified MP distribution.
//  No eigenvalue below the bound -> P = M, sigma2 = 0.
//
//  s : singular values (descending), length M = min(rows, cols)
//  N : prod(dims of the input patch) / M, as in the authors' implementation
// ============================================================
inline NoiseEstimate estimate_noise_upper_bound(const Vector& s, double N)
{
    const int    M     = (int)s.size();
    const double edge2 = (std::sqrt((double)M) + std::sqrt(N))
                       * (std::sqrt((double)M) + std::sqrt(N));

    std::vector<double> tail(M + 1, 0.0);
    for (int k = M - 1; k >= 0; --k) tail[k] = tail[k + 1] + s(k) * s(k);

    for (int p = 0; p < M; ++p)
    {
        const double sigma2_p = tail[p] / ((double)(M - p) * (N - (double)p));
        if (s(p) * s(p) < sigma2_p * edge2)
            return { sigma2_p, (p == 0 && std::min((double)M, N) == 1.0) ? 1 : p };
    }
    return { 0.0, M };
}

// ============================================================
//  discard_noise
// ============================================================
template <typename T>
inline DiscardResult<T> discard_noise(
    const MatrixT<T>& U, const Vector& s, const MatrixT<T>& V, double sigma2)
{
    const int    M      = (int)U.rows();
    const int    N      = (int)V.rows();
    const double cutoff = sigma2 * (std::sqrt((double)M) + std::sqrt((double)N))
                                 * (std::sqrt((double)M) + std::sqrt((double)N));
    int P = 0;
    while (P < (int)s.size() && s(P) * s(P) > cutoff) ++P;

    if (P == 0) return { U.leftCols(1).eval(), s.head(1).eval(), V.leftCols(1).eval(), 0 };
    return { U.leftCols(P).eval(), s.head(P).eval(), V.leftCols(P).eval(), P };
}

// ============================================================
//  apply_optimal_shrinkage
//  Gavish-Donoho optimal shrinkage (Frobenius loss).
//  M and N are the RESIDUAL noise-subspace dimensions (full_M - P, full_N - P).
//  Only called when P > 0 (caller's responsibility).
// ============================================================
inline Vector apply_optimal_shrinkage(const Vector& s, int M, int N, double sigma2)
{
    const double mn2   = (double)(N - M) * (double)(N - M);
    const double coeff = 2.0 * (double)(M + N) * sigma2;
    Vector out = s.array().square();
    out = (out.array() - coeff
           + mn2 * sigma2 * sigma2 / out.array().max(1e-12)
          ).max(0.0).sqrt();
    return out;
}

// ============================================================
//  denoise_array_tmppca
//
//  Single-patch tMPPCA denoiser.
//
//  Parameters
//  ----------
//  ptr             : Fortran-order (col-major) data pointer
//  dims            : tensor shape after mode grouping
//  optim_shrinkage : apply Gavish-Donoho optimal singular-value shrinkage
//  joint_noise_est : pool noise estimates from all modes (only meaningful
//                    when dims.size() >= 3; ignored for 2-mode data)
//  estimator       : noise-estimation criterion (default: Symmetric)
//
//  P has 1 entry for a matrix (nd == 2) and nd entries for a tensor
//  (Olesen et al. 2022, Eqs. 6 and 8; used by the SNR-gain formula).
// ============================================================
//  T = double or std::complex<double>. For complex data sigma2 = E|n|^2 and the
//  MP / Gavish-Donoho formulas are unchanged. The mode-n core passed to the
//  next level is conj(V) * S (= (U^H X)^T), which reduces to V * S for real T.
// ============================================================
template <typename T>
inline DenoiseResult<T> denoise_array_tmppca(
    const T*                    ptr,
    const std::vector<ssize_t>& dims,
    bool                        optim_shrinkage,
    bool                        joint_noise_est,
    NoiseEstimator              estimator = NoiseEstimator::Symmetric)
{
    const int    nd          = (int)dims.size();
    const size_t total_elems = std::accumulate(
        dims.begin(), dims.end(), size_t(1), std::multiplies<size_t>());
    const int    nP          = (nd <= 2) ? 1 : nd;

    // Special case: matrix with a singleton dimension (nothing to denoise)
    if (nd <= 2 && std::min(dims[0], (ssize_t)(total_elems / dims[0])) <= 1)
        return { Eigen::Map<const MatrixT<T>>(ptr, dims[0], total_elems / dims[0]), 0.0,
                 std::vector<int>(1, 1) };

    // --------------------------------------------------------
    // SIGMA ESTIMATION PASS
    // --------------------------------------------------------
    // joint_noise_est is only beneficial when nd >= 3.
    // For nd == 2 a single estimation SVD is both sufficient and correct.
    const int nSVD = (joint_noise_est && nd > 2) ? nd : 1;

    MatrixT<T> X_work = Eigen::Map<const MatrixT<T>>(ptr, dims[0], total_elems / dims[0]);

    // N: max(rows, cols) for Symmetric; prod(dims) / M for UpperBound
    struct ModeInfo { Vector s; ssize_t rows, cols; int P; double N; };
    auto estimate = [&](const Vector& s, ssize_t rows, ssize_t cols) -> ModeInfo {
        if (estimator == NoiseEstimator::UpperBound)
        {
            const double N = (double)total_elems / (double)s.size();
            return { s, rows, cols, estimate_noise_upper_bound(s, N).P, N };
        }
        return { s, rows, cols, estimate_noise(s, (int)rows, (int)cols).P,
                 (double)std::max(rows, cols) };
    };
    std::vector<ModeInfo> modes;
    modes.reserve(nSVD);

    MatrixT<T> n0_U, n0_V;
    Vector n0_s;

    for (int n = 0; n < nSVD; ++n)
    {
        const ssize_t rows = dims[n];
        const ssize_t cols = (ssize_t)X_work.size() / rows;
        MatrixT<T> Xc = Eigen::Map<const MatrixT<T>>(X_work.data(), rows, cols);

        if (n == 0)
        {
            Eigen::BDCSVD<MatrixT<T>> svd(Xc, Eigen::ComputeThinU | Eigen::ComputeThinV);
            n0_s = svd.singularValues().eval();
            n0_U = svd.matrixU().eval();
            n0_V = svd.matrixV().eval();

            modes.push_back(estimate(n0_s, rows, cols));
            X_work.noalias() = n0_V.conjugate() * n0_s.template cast<T>().asDiagonal();
        }
        else
        {
            Eigen::BDCSVD<MatrixT<T>> svd(Xc, Eigen::ComputeThinV);
            const Vector s = svd.singularValues().eval();
            const MatrixT<T> V = svd.matrixV().eval();

            modes.push_back(estimate(s, rows, cols));
            X_work.noalias() = V.conjugate() * s.template cast<T>().asDiagonal();
        }
    }

    // Combined noise estimate
    double num = 0.0, denom = 0.0;
    for (const auto& m : modes)
    {
        for (int k = m.P; k < (int)m.s.size(); ++k) num += m.s(k) * m.s(k);
        denom += ((double)m.s.size() - m.P) * (m.N - m.P);   // = (rows-P)(cols-P) for Symmetric
    }
    double sigma2 = (denom > 0.0) ? num / denom : 0.0;

    // Re-derive per-mode P from combined sigma2
    for (auto& m : modes)
    {
        const double edge   = std::sqrt((double)m.rows) + std::sqrt((double)m.cols);
        const double cutoff = sigma2 * edge * edge;
        m.P = 0;
        while (m.P < (int)m.s.size() && m.s(m.P) * m.s(m.P) > cutoff) ++m.P;
    }

    // --------------------------------------------------------
    // RECURSIVE SVD PASS
    // --------------------------------------------------------
    const int nd_rec = (nd <= 2) ? 1 : nd;

    std::vector<MatrixT<T>> U_list;
    std::vector<int>     P_list;
    std::vector<ssize_t> cols_list;
    U_list.reserve(nd_rec);
    P_list.reserve(nd_rec);
    cols_list.reserve(nd_rec);

    X_work = Eigen::Map<const MatrixT<T>>(ptr, dims[0], total_elems / dims[0]);

    for (int n = 0; n < nd_rec; ++n)
    {
        const ssize_t rows = dims[n];
        const ssize_t cols = (ssize_t)X_work.size() / rows;
        cols_list.push_back(cols);

        DiscardResult<T> dr;
        if (n == 0)
            dr = discard_noise(n0_U, n0_s, n0_V, sigma2);
        else
        {
            MatrixT<T> Xc = Eigen::Map<const MatrixT<T>>(X_work.data(), rows, cols);
            Eigen::BDCSVD<MatrixT<T>> svd(Xc, Eigen::ComputeThinU | Eigen::ComputeThinV);
            dr = discard_noise(svd.matrixU(), svd.singularValues(),
                               svd.matrixV(), sigma2);
        }

        if (optim_shrinkage && n == nd_rec - 1 && dr.P > 0)
        {
            // Pass residual noise-subspace dims (M-P, N-P) per Gavish-Donoho
            const int Mr = std::max((int)dr.U.rows() - dr.P, 1);
            const int Nr = std::max((int)dr.V.rows() - dr.P, 1);
            dr.s = apply_optimal_shrinkage(dr.s, Mr, Nr, sigma2);
        }

        MatrixT<T> V_keep = dr.V;
        Vector s_keep = dr.s;

        U_list.push_back(std::move(dr.U));
        P_list.push_back(dr.P);

        if (dr.P == 0) break;

        X_work.noalias() = V_keep.conjugate() * s_keep.template cast<T>().asDiagonal();
    }

    // --------------------------------------------------------
    // BACKWARD RECONSTRUCTION
    // --------------------------------------------------------
    const int num_levels = (int)U_list.size();

    for (int n = num_levels - 1; n >= 0; --n)
    {
        if (P_list[n] == 0)
            X_work = MatrixT<T>::Zero(dims[n], cols_list[n]);
        else
        {
            const int P = P_list[n];
            MatrixT<T> tmp = Eigen::Map<const MatrixT<T>>(X_work.data(), X_work.size() / P, P);
            X_work.noalias() = U_list[n] * tmp.transpose();
        }
    }

    P_list.resize(nP, 0);
    return { std::move(X_work), sigma2, std::move(P_list) };
}