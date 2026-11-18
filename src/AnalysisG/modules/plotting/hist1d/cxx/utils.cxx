#include <visual/TH1F.h>

void th1f::__category__(axial_t* axi){
    if (!axi -> label.size()){return;}
    axi -> bins = axi -> label.size(); 
    axi -> max  = axi -> label.size()-1; 
    axi -> min  = 0.0;
    axi -> step = 1.0; 

    std::vector<std::string>         lgl(axi -> label.size()); 
    std::vector<std::vector<double>> llb(axi -> label.size()); 
    std::map<std::string, int>::iterator it = axi -> label.begin();
    for (; it != axi -> label.end(); ++it){
        int idx = it -> second; 
        merge_data(&llb[idx], axi -> data[idx] -> weight);
        this -> pflush(&axi -> data[idx]); 
        lgl[idx] = it -> first; 
    }
    this -> fax -> barstacked(llb); 
    axi -> ax -> ticklabels(lgl);
    this -> fig -> show(); 
}

//void th1f::__set_bin_content__(int bin, double val){
//    if (bin < 0){return;}
//    this -> custom_bins[bin] = val;
//    if (int(this -> yData.size()) <= bin){
//        this -> yData.resize(size_t(bin) + 1, 0.0);
//    }
//    this -> yData[size_t(bin)] = val;
//}
//
//void th1f::__set_bin_error__(int bin, double err){
//    if (bin < 0){return;}
//    if (int(this -> yError.size()) <= bin){
//        this -> yError.resize(size_t(bin) + 1, 0.0);
//    }
//    this -> yError[size_t(bin)] = err;
//}
//
//std::vector<double> th1f::__get_bin_edges__(std::vector<th1f*>* list){
//    std::vector<double>* vxdata = &this -> x_axis -> vdata; 
//    if (vxdata -> size() > 1){
//        this -> __sort__(vxdata); 
//        this -> x_axis -> min = this -> min(vxdata);
//        this -> x_axis -> max = this -> max(vxdata);
//        this -> x_axis -> bins = vxdata -> size() - 1;
//        return *vxdata; 
//    }
//
//    size_t max_l = this -> x_axis -> label.size(); 
//    for (size_t x(0); x < list -> size(); ++x){
//        size_t h = (*list)[x] -> x_axis -> label.size();
//        max_l = (h > max_l) ? h : max_l;
//    }
//
//    if (!max_l){return *vxdata;}
//    this -> x_axis -> min  = 0.0f;
//    this -> x_axis -> max  = max_l;
//    this -> x_axis -> bins = max_l;
//    return matplot::linspace(0.0, double(max_l), max_l + 1);
//}
//
