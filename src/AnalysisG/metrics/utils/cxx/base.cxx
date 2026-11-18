#include <dtypes/linking.h>
#include <utils/base.h>
#include <tools/tools.h>
#include <cmath>

float edge_acc(std::vector<int>* pred, std::vector<int>* truth){
    if (!pred -> size()) { return 0.0; }
    float tp = 0, tn = 0;
    float fp = 0, fn = 0;
    for (size_t i(0); i < pred -> size(); ++i) {
        int p = pred -> at(i); 
        int t = truth -> at(i); 
        tp += (t == 1) * (p == 1); 
        tn += (t == 0) * (p == 1); 
        fp += (t == 1) * (p == 0); 
        fn += (t == 0) * (p == 0); 
    }
    return (tp + fn) / (tp + tn + fn + fp);
}

int get_maxidx(std::vector<float>* acx){
    int idx = 0; 
    float v = acx -> at(0); 
    for (size_t x(0); x < acx -> size(); ++x){
        if (acx -> at(x) < v){continue;}
        v = acx -> at(x); idx = x; 
    }
    return idx; 
}

double penalty(
    std::vector<double>* err, 
    std::vector<double>* trh, 
    std::vector<double>* arr
){
    double a = (tools::sum(err) - tools::sum(trh)); 
    double s = (arr && arr -> size()) ? tools::sum(arr) : 0.0;
    double b = (s != 0.0) ? s : 1.0; 
    double c = a / b; 
    return std::sqrt( 1.0L / (1.0L + c * c) ); 
}

bool build_roc(
    const std::vector<int>* truth,
    const std::vector<std::vector<float>>* scores,
    int target_cls,
    int grid_pts,
    std::vector<double>* fpr_out,
    std::vector<double>* tpr_out,
    double* auc_out
){
    if (!truth || !scores || grid_pts < 2){return false;}
    size_t n_ev = std::min(truth -> size(), scores -> size());
    if (!n_ev){return false;}

    std::vector<std::pair<float, int>> pts;
    pts.reserve(n_ev);

    long pos = 0;
    long neg = 0;
    for (size_t i(0); i < n_ev; ++i){
        if (int((*scores)[i].size()) <= target_cls){continue;}
        int lbl = ((*truth)[i] == target_cls) ? 1 : 0;
        if (lbl){++pos;}
        else {++neg;}
        pts.push_back({(*scores)[i][target_cls], lbl});
    }
    if (pos == 0 || neg == 0){return false;}

    std::sort(
        pts.begin(), pts.end(),
        [](const std::pair<float, int>& a, const std::pair<float, int>& b){
            return a.first > b.first;
        }
    );

    std::vector<double> r_fpr;
    std::vector<double> r_tpr;
    r_fpr.reserve(pts.size() + 1);
    r_tpr.reserve(pts.size() + 1);
    r_fpr.push_back(0.0);
    r_tpr.push_back(0.0);

    long tp = 0;
    long fp = 0;
    size_t idx = 0;
    size_t m = pts.size();
    while (idx < m){
        float thr = pts[idx].first;
        while (idx < m && pts[idx].first == thr){
            if (pts[idx].second == 1){++tp;}
            else {++fp;}
            ++idx;
        }
        r_fpr.push_back(double(fp) / double(neg));
        r_tpr.push_back(double(tp) / double(pos));
    }

    double auc = 0.0;
    for (size_t k(1); k < r_fpr.size(); ++k){
        auc += 0.5 * (r_tpr[k] + r_tpr[k - 1]) * (r_fpr[k] - r_fpr[k - 1]);
    }
    if (auc_out){*auc_out = auc;}

    fpr_out -> assign(grid_pts, 0.0);
    tpr_out -> assign(grid_pts, 0.0);
    size_t seg = 0;
    for (int g = 0; g < grid_pts; ++g){
        double x = double(g) / double(grid_pts - 1);
        (*fpr_out)[g] = x;
        if (g == 0){(*tpr_out)[g] = 0.0; continue;}
        if (g == grid_pts - 1){(*tpr_out)[g] = 1.0; continue;}

        while (seg + 1 < r_fpr.size() && r_fpr[seg + 1] <= x){++seg;}
        double dx = r_fpr[seg + 1] - r_fpr[seg];
        double dy = r_tpr[seg + 1] - r_tpr[seg];
        double t  = (dx > 0.0) ? ((x - r_fpr[seg]) / dx) : 0.0;
        (*tpr_out)[g] = r_tpr[seg] + t * dy;
    }
    return true;
}

bool score_clip_window(
    std::vector<double>* valid_scores,
    double q_low,
    double q_high,
    double* out_lo,
    double* out_hi
){
    if (!valid_scores || valid_scores -> size() < 2){
        if (out_lo){*out_lo = -1e9;}
        if (out_hi){*out_hi =  1e9;}
        return false;
    }
    std::sort(valid_scores -> begin(), valid_scores -> end());
    size_t n = valid_scores -> size();

    auto interp_q = [&](double q) -> double {
        if (q <= 0.0){return (*valid_scores)[0];}
        if (q >= 1.0){return (*valid_scores)[n - 1];}
        double pos = q * double(n - 1);
        size_t lo  = size_t(pos);
        size_t hi  = (lo + 1 < n) ? (lo + 1) : lo;
        double f   = pos - double(lo);
        return (*valid_scores)[lo] * (1.0 - f) + (*valid_scores)[hi] * f;
    };

    if (out_lo){*out_lo = interp_q(q_low);}
    if (out_hi){*out_hi = interp_q(q_high);}
    return true;
}

void decode_ranking(prc_t* ptr){
    long _chn = ptr -> chn; 

    int xhn = std::abs(_chn); 
    int n = xhn / 1000;
    int l = (xhn - n * 1000) / 100;
    int b = (xhn - n * 1000 - l * 100) / 10; 
    int p = (xhn - n * 1000 - l * 100 - b * 10); 

    ptr -> n_other  = n;
    ptr -> n_lepton = l;
    ptr -> n_bquark = b;

    if (l >= 1 && l < 3 && b == 1 && p == 2){p = 2;} 
    else {p = 0;}

    ptr -> valid = (p == 2);
    if (_chn < 0 && int(p / 2)){ptr -> dcy = channel_e::hadronic;}
    if (_chn > 0 && int(p / 2)){ptr -> dcy = channel_e::leptonic;}

    ptr -> pt *= 0.001; ptr -> mass *= 0.001; ptr -> energy *= 0.001; 
}

