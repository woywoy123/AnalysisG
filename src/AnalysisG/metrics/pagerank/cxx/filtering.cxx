#include <metrics/filtering.h>

void quality(
    std::vector<double>* rec, std::vector<double>* wgt, 
    std::vector<double>* tru, std::vector<double>* err
){
    size_t rrl = rec -> size(); 
    size_t rtl = tru -> size();

    if (!(rrl + rtl)){
        err -> push_back(penalty(rec, tru, nullptr)); 
        return;
    } 
    if (rrl && !rtl){
        err -> push_back(penalty(rec, tru, nullptr)); 
        return; 
    } 
    std::vector<double> tp, tw;
    while (true){
        if (!rrl || !rtl){
            err -> push_back(penalty(rec, tru, (tp.size()) ? &tp : nullptr)); 
            (*rec) = tp;
            (*wgt) = tw;
            break; 
        }
    
        std::vector<double> a, b; 
        std::vector<double> tp_t, tp_w;
        std::map<double, std::pair<int, int>> sx; 
        for (size_t x(0); x < rrl; ++x){
            for (size_t y(0); y < rtl; ++y){
                double dl = ((*rec)[x] - (*tru)[y]) * ((*rec)[x] - (*tru)[y]); 
                if (!sx.count(dl)){sx[dl] = {int(x), int(y)};}
            }
        }

        double mx_ = sx.begin() -> first; 
        if (mx_ >= 100){
            a = tp; b = tw; 
            for (size_t x(0); x < rec -> size(); ++x){
                a.push_back((*rec)[x]); 
                b.push_back((*wgt)[x]);
            }
            err -> push_back( penalty(rec, tru, (tp.size()) ? &tp : nullptr) ); 
            (*rec) = a;
            (*wgt) = b;
            return; 
        }

        // ------ Truth ----- //
        int j = sx[mx_].second;
        for (size_t x(0); x < tru -> size(); ++x){
            if (j == int(x)){continue;}
            tp_t.push_back((*tru)[x]);
        }
        (*tru) = tp_t; 

        // ------ Matched ------ //
        tp_t.clear();
        j = sx[mx_].first; 
        for (size_t x(0); x < rec -> size(); ++x){
            if (j != int(x)){
                tp_t.push_back((*rec)[x]); 
                tp_w.push_back((*wgt)[x]);
                continue;
            }
            tp.push_back((*rec)[x]); 
            tw.push_back((*wgt)[x]);
        }
        (*rec) = tp_t; rrl = rec -> size(); 
        (*wgt) = tp_w; rtl = tru -> size();
    } 
}


