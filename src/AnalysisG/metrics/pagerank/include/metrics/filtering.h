#ifndef METRIC_UTILS_FILTERING_H
#define METRIC_UTILS_FILTERING_H

#include <dtypes/denums.h>
#include <dtypes/params.h>
#include <utils/base.h>
#include <string>

void quality(
    std::vector<double>* rec, 
    std::vector<double>* wgt, 
    std::vector<double>* tru, 
    std::vector<double>* err
); 

#endif
