#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

struct Config {
    int n_parcels = 100;
    int n_networks = 7;
    int n_trs = 600;
    double tr = 0.72;
    double neural_scale = 1.0;
    double arousal_scale = 0.85;
    double vascular_scale = 1.0;
    double noise_scale = 0.45;
    unsigned int seed = 42;
    std::string out_dir = "results";
};

// Canonical double-gamma HRF normalized to unit L2 energy
std::vector<double> build_double_gamma_hrf(double tr, double duration_sec = 32.0) {
    int len = static_cast<int>(std::ceil(duration_sec / tr));
    std::vector<double> hrf(len, 0.0);
    double sum_sq = 0.0;
    for (int i = 0; i < len; ++i) {
        double t = i * tr;
        if (t <= 0.0) continue;
        double peak = std::pow(t, 5.0) * std::exp(-t) / 120.0;
        double undershoot = std::pow(t, 15.0) * std::exp(-t) / (6.0 * 1.307674368e12);
        hrf[i] = peak - undershoot;
        sum_sq += hrf[i] * hrf[i];
    }
    double norm = std::sqrt(sum_sq);
    if (norm > 1e-12) {
        for (double& v : hrf) v /= norm;
    }
    return hrf;
}

std::vector<double> convolve_causal(const std::vector<double>& sig, const std::vector<double>& kernel) {
    int T = static_cast<int>(sig.size());
    int K = static_cast<int>(kernel.size());
    std::vector<double> out(T, 0.0);
    for (int t = 0; t < T; ++t) {
        double acc = 0.0;
        int k_max = std::min(t + 1, K);
        for (int k = 0; k < k_max; ++k) {
            acc += sig[t - k] * kernel[k];
        }
        out[t] = acc;
    }
    return out;
}

void zscore_inplace(std::vector<double>& v) {
    double mean = std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
    double sq = 0.0;
    for (double x : v) sq += (x - mean) * (x - mean);
    double sd = std::sqrt(sq / static_cast<double>(v.size()));
    if (sd < 1e-12) sd = 1.0;
    for (double& x : v) x = (x - mean) / sd;
}

double pearson_r(const std::vector<double>& a, const std::vector<double>& b) {
    int n = static_cast<int>(a.size());
    double ma = std::accumulate(a.begin(), a.end(), 0.0) / n;
    double mb = std::accumulate(b.begin(), b.end(), 0.0) / n;
    double num = 0.0, da = 0.0, db = 0.0;
    for (int i = 0; i < n; ++i) {
        double xa = a[i] - ma;
        double xb = b[i] - mb;
        num += xa * xb;
        da += xa * xa;
        db += xb * xb;
    }
    double denom = std::sqrt(da * db);
    return (denom > 1e-12) ? (num / denom) : 0.0;
}

// Fractional sample delay via linear interpolation to model arterial-to-venous transit lags
std::vector<double> shift_signal(const std::vector<double>& sig, double lag_samples) {
    int T = static_cast<int>(sig.size());
    std::vector<double> shifted(T, 0.0);
    for (int t = 0; t < T; ++t) {
        double src = static_cast<double>(t) - lag_samples;
        int i0 = static_cast<int>(std::floor(src));
        double frac = src - i0;
        int c0 = std::clamp(i0, 0, T - 1);
        int c1 = std::clamp(i0 + 1, 0, T - 1);
        shifted[t] = (1.0 - frac) * sig[c0] + frac * sig[c1];
    }
    return shifted;
}

std::vector<double> moving_average(const std::vector<double>& sig, int half_win) {
    int T = static_cast<int>(sig.size());
    std::vector<double> out(T, 0.0);
    for (int t = 0; t < T; ++t) {
        double acc = 0.0;
        int cnt = 0;
        for (int w = -half_win; w <= half_win; ++w) {
            int idx = std::clamp(t + w, 0, T - 1);
            acc += sig[idx];
            ++cnt;
        }
        out[t] = acc / cnt;
    }
    return out;
}

// Ordinary least-squares projection with small diagonal ridge for numerical stability
std::vector<double> regress_out(const std::vector<double>& y, const std::vector<std::vector<double>>& X) {
    int T = static_cast<int>(y.size());
    int P = static_cast<int>(X.size());
    if (P == 0) return y;

    std::vector<std::vector<double>> A(P, std::vector<double>(P + 1, 0.0));
    for (int i = 0; i < P; ++i) {
        for (int j = 0; j < P; ++j) {
            double s = 0.0;
            for (int t = 0; t < T; ++t) s += X[i][t] * X[j][t];
            A[i][j] = s;
        }
        A[i][i] += 1e-8;
        double sy = 0.0;
        for (int t = 0; t < T; ++t) sy += X[i][t] * y[t];
        A[i][P] = sy;
    }

    for (int col = 0; col < P; ++col) {
        int pivot = col;
        for (int row = col + 1; row < P; ++row) {
            if (std::fabs(A[row][col]) > std::fabs(A[pivot][col])) pivot = row;
        }
        std::swap(A[col], A[pivot]);
        if (std::fabs(A[col][col]) < 1e-12) continue;
        for (int row = col + 1; row < P; ++row) {
            double factor = A[row][col] / A[col][col];
            for (int k = col; k <= P; ++k) A[row][k] -= factor * A[col][k];
        }
    }

    std::vector<double> beta(P, 0.0);
    for (int i = P - 1; i >= 0; --i) {
        double sum = A[i][P];
        for (int j = i + 1; j < P; ++j) sum -= A[i][j] * beta[j];
        beta[i] = (std::fabs(A[i][i]) > 1e-12) ? (sum / A[i][i]) : 0.0;
    }

    std::vector<double> resid = y;
    for (int p = 0; p < P; ++p) {
        for (int t = 0; t < T; ++t) resid[t] -= beta[p] * X[p][t];
    }
    return resid;
}

std::vector<double> compute_upper_tri_fc(const std::vector<std::vector<double>>& bold) {
    int N = static_cast<int>(bold.size());
    std::vector<double> edges;
    edges.reserve(N * (N - 1) / 2);
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            edges.push_back(pearson_r(bold[i], bold[j]));
        }
    }
    return edges;
}

int main(int argc, char* argv[]) {
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--vascular-scale" && i + 1 < argc) cfg.vascular_scale = std::stod(argv[++i]);
        else if (arg == "--arousal-scale" && i + 1 < argc) cfg.arousal_scale = std::stod(argv[++i]);
        else if (arg == "--neural-scale" && i + 1 < argc) cfg.neural_scale = std::stod(argv[++i]);
        else if (arg == "--noise-scale" && i + 1 < argc) cfg.noise_scale = std::stod(argv[++i]);
        else if (arg == "--seed" && i + 1 < argc) cfg.seed = static_cast<unsigned int>(std::stoul(argv[++i]));
        else if (arg == "--out-dir" && i + 1 < argc) cfg.out_dir = argv[++i];
    }

    std::mt19937 rng(cfg.seed);
    std::normal_distribution<double> norm01(0.0, 1.0);
    std::uniform_real_distribution<double> unif01(0.0, 1.0);

    auto hrf = build_double_gamma_hrf(cfg.tr);

    // 1. Modular neural network dynamics convolved with double-gamma HRF
    std::vector<std::vector<double>> net_ts(cfg.n_networks, std::vector<double>(cfg.n_trs, 0.0));
    for (int k = 0; k < cfg.n_networks; ++k) {
        std::vector<double> spikes(cfg.n_trs, 0.0);
        for (int t = 0; t < cfg.n_trs; ++t) spikes[t] = norm01(rng);
        net_ts[k] = convolve_causal(spikes, hrf);
        zscore_inplace(net_ts[k]);
    }

    // 2. Slow autonomic arousal wave (~0.022 Hz + ~0.041 Hz)
    std::vector<double> arousal_raw(cfg.n_trs, 0.0);
    for (int t = 0; t < cfg.n_trs; ++t) {
        double sec = t * cfg.tr;
        arousal_raw[t] = 0.65 * std::sin(2.0 * M_PI * 0.022 * sec + 0.4)
                       + 0.35 * std::cos(2.0 * M_PI * 0.041 * sec - 0.8)
                       + 0.20 * norm01(rng);
    }
    std::vector<double> arousal_ts = convolve_causal(arousal_raw, hrf);
    zscore_inplace(arousal_ts);

    // 3. Systemic low-frequency vascular oscillation (sLFO, ~0.068 Hz + ~0.095 Hz)
    std::vector<double> vascular_base(cfg.n_trs, 0.0);
    for (int t = 0; t < cfg.n_trs; ++t) {
        double sec = t * cfg.tr;
        vascular_base[t] = 0.60 * std::sin(2.0 * M_PI * 0.068 * sec + 1.1)
                         + 0.40 * std::sin(2.0 * M_PI * 0.095 * sec + 2.3)
                         + 0.15 * norm01(rng);
    }
    zscore_inplace(vascular_base);

    std::vector<int> parcel_net(cfg.n_parcels);
    std::vector<double> arousal_weight(cfg.n_parcels);
    std::vector<double> vascular_weight(cfg.n_parcels);
    std::vector<double> true_lag_sec(cfg.n_parcels);

    std::vector<std::vector<double>> neural_bold(cfg.n_parcels, std::vector<double>(cfg.n_trs, 0.0));
    std::vector<std::vector<double>> mixed_bold(cfg.n_parcels, std::vector<double>(cfg.n_trs, 0.0));
    std::vector<std::vector<double>> parcel_vascular(cfg.n_parcels, std::vector<double>(cfg.n_trs, 0.0));

    for (int i = 0; i < cfg.n_parcels; ++i) {
        parcel_net[i] = i % cfg.n_networks;
        arousal_weight[i] = 0.65 + 0.55 * std::cos(M_PI * static_cast<double>(i) / cfg.n_parcels);
        vascular_weight[i] = 0.70 + 0.50 * unif01(rng);
        true_lag_sec[i] = -2.5 + 5.0 * (static_cast<double>(i) / (cfg.n_parcels - 1));

        std::vector<double> local_spikes(cfg.n_trs, 0.0);
        for (int t = 0; t < cfg.n_trs; ++t) local_spikes[t] = norm01(rng);
        auto local_hrf = convolve_causal(local_spikes, hrf);
        zscore_inplace(local_hrf);

        for (int t = 0; t < cfg.n_trs; ++t) {
            neural_bold[i][t] = cfg.neural_scale * (0.85 * net_ts[parcel_net[i]][t] + 0.15 * local_hrf[t]);
        }

        auto v_shifted = shift_signal(vascular_base, true_lag_sec[i] / cfg.tr);
        zscore_inplace(v_shifted);
        parcel_vascular[i] = v_shifted;

        for (int t = 0; t < cfg.n_trs; ++t) {
            mixed_bold[i][t] = neural_bold[i][t]
                             + cfg.arousal_scale * arousal_weight[i] * arousal_ts[t]
                             + cfg.vascular_scale * vascular_weight[i] * parcel_vascular[i][t]
                             + cfg.noise_scale * norm01(rng);
        }
    }

    std::vector<double> global_mean(cfg.n_trs, 0.0);
    for (int t = 0; t < cfg.n_trs; ++t) {
        for (int i = 0; i < cfg.n_parcels; ++i) global_mean[t] += mixed_bold[i][t];
        global_mean[t] /= cfg.n_parcels;
    }

    // High-pass emphasis isolates fast vascular waves for per-parcel transit-lag estimation
    std::vector<double> hf_gs(cfg.n_trs, 0.0);
    for (int t = 1; t < cfg.n_trs; ++t) hf_gs[t] = global_mean[t] - 0.85 * global_mean[t - 1];
    zscore_inplace(hf_gs);

    std::vector<double> est_lag_samples(cfg.n_parcels, 0.0);
    for (int i = 0; i < cfg.n_parcels; ++i) {
        std::vector<double> hf_parcel(cfg.n_trs, 0.0);
        for (int t = 1; t < cfg.n_trs; ++t) hf_parcel[t] = mixed_bold[i][t] - 0.85 * mixed_bold[i][t - 1];
        zscore_inplace(hf_parcel);

        double best_r = -2.0;
        double best_lag = 0.0;
        for (int step = -20; step <= 20; ++step) {
            double cand_lag = step * 0.25;
            auto shifted = shift_signal(hf_gs, cand_lag);
            double r = pearson_r(hf_parcel, shifted);
            if (r > best_r) {
                best_r = r;
                best_lag = cand_lag;
            }
        }
        est_lag_samples[i] = best_lag;
    }

    // Slow low-frequency global component (~10.8 s window at TR=0.72s) for arousal-preserving cleanup
    std::vector<double> slow_gs = moving_average(global_mean, 7);
    zscore_inplace(slow_gs);

    std::vector<std::string> methods = {
        "No_GSR",
        "Mean_GSR",
        "Lag_Adjusted_GSR",
        "Arousal_Preserving_Reg",
        "Oracle_Physio_Reg"
    };

    auto gt_fc = compute_upper_tri_fc(neural_bold);

    std::ofstream summary_csv(cfg.out_dir + "/metrics_summary.csv");
    summary_csv << "method,neural_fc_r,neural_fc_mae,arousal_r2_retained,vascular_r2_leaked,neural_ts_r\n";

    std::ofstream ts_csv(cfg.out_dir + "/representative_traces.csv");
    ts_csv << "tr,time_sec,gt_arousal,gt_vascular_p90,mixed_p90,mean_gsr_p90,lag_adj_p90,arousal_pres_p90,oracle_p90\n";

    std::vector<std::vector<double>> p90_traces(5);

    for (size_t m = 0; m < methods.size(); ++m) {
        const std::string& method = methods[m];
        std::vector<std::vector<double>> cleaned(cfg.n_parcels, std::vector<double>(cfg.n_trs, 0.0));

        for (int i = 0; i < cfg.n_parcels; ++i) {
            if (method == "No_GSR") {
                cleaned[i] = mixed_bold[i];
            } else if (method == "Mean_GSR") {
                cleaned[i] = regress_out(mixed_bold[i], {global_mean});
            } else if (method == "Lag_Adjusted_GSR") {
                auto lag_gs = shift_signal(global_mean, est_lag_samples[i]);
                cleaned[i] = regress_out(mixed_bold[i], {lag_gs});
            } else if (method == "Arousal_Preserving_Reg") {
                auto vasc_only = regress_out(global_mean, {slow_gs});
                auto lag_vasc = shift_signal(vasc_only, est_lag_samples[i]);
                cleaned[i] = regress_out(mixed_bold[i], {lag_vasc});
            } else if (method == "Oracle_Physio_Reg") {
                cleaned[i] = regress_out(mixed_bold[i], {parcel_vascular[i], arousal_ts});
            }
        }

        p90_traces[m] = cleaned[90];

        auto est_fc = compute_upper_tri_fc(cleaned);
        double fc_r = pearson_r(gt_fc, est_fc);
        double fc_mae = 0.0;
        for (size_t e = 0; e < gt_fc.size(); ++e) fc_mae += std::fabs(gt_fc[e] - est_fc[e]);
        fc_mae /= static_cast<double>(gt_fc.size());

        double arousal_r2_sum = 0.0;
        double vasc_r2_sum = 0.0;
        double neur_r_sum = 0.0;
        for (int i = 0; i < cfg.n_parcels; ++i) {
            double ra = pearson_r(cleaned[i], arousal_ts);
            arousal_r2_sum += ra * ra;
            double rv = pearson_r(cleaned[i], parcel_vascular[i]);
            vasc_r2_sum += rv * rv;
            neur_r_sum += pearson_r(cleaned[i], neural_bold[i]);
        }

        summary_csv << method << ","
                    << std::fixed << std::setprecision(6)
                    << fc_r << ","
                    << fc_mae << ","
                    << (arousal_r2_sum / cfg.n_parcels) << ","
                    << (vasc_r2_sum / cfg.n_parcels) << ","
                    << (neur_r_sum / cfg.n_parcels) << "\n";
    }

    for (int t = 0; t < cfg.n_trs; ++t) {
        ts_csv << t << "," << std::fixed << std::setprecision(3) << (t * cfg.tr) << ","
               << std::setprecision(6)
               << arousal_ts[t] << ","
               << parcel_vascular[90][t] << ","
               << p90_traces[0][t] << ","
               << p90_traces[1][t] << ","
               << p90_traces[2][t] << ","
               << p90_traces[3][t] << ","
               << p90_traces[4][t] << "\n";
    }

    return 0;
}
