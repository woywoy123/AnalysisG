#ifndef METRIC_UTILS_BASE_H
#define METRIC_UTILS_BASE_H
#include <vector>

struct prc_t; 

double penalty(
    std::vector<double>* err, std::vector<double>* trh, std::vector<double>* arr
); 

float edge_acc(
    std::vector<int>* pred, std::vector<int>* truth
); 

int get_maxidx(std::vector<float>* val); 

bool build_roc(
    const std::vector<int>* truth,
    const std::vector<std::vector<float>>* scores,
    int target_cls,
    int grid_pts,
    std::vector<double>* fpr_out,
    std::vector<double>* tpr_out,
    double* auc_out
);

bool score_clip_window(
    std::vector<double>* valid_scores,
    double q_low,
    double q_high,
    double* out_lo,
    double* out_hi
);

void decode_ranking(prc_t* ptr); 

#endif
