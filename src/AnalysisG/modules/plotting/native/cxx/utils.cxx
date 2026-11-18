#include <visual/base.h>

void visualbase::__units__(std::string* stx, axial_t* axi, int prec){
    if (!this -> has_string(stx, "<units>")){return;}
    float _w = (axi -> max - axi -> min) / float(axi -> bins); 
    this -> replace(stx, "<units>", this -> to_string( _w, prec)); 
}

void visualbase::__ticks__(axial_t* axi){
    if (axi -> step <= 0){return;}

    int   b = 0; 
    float s = axi -> min; 
    axi -> ticks.clear(); 
    while (s <= axi -> max){
        axi -> ticks.push_back(s);
        s += axi -> step; ++b; 
    }
    axi -> bins = b; 
}

void visualbase::__axis__(axial_t* axi){
    std::string tlt = axi -> title; 
    switch (axi -> dim){
        case axial_enum::x: axi -> ax = &this -> fax -> x_axis(); break; 
        case axial_enum::y: axi -> ax = &this -> fax -> y_axis(); break; 
        case axial_enum::z: axi -> ax = &this -> fax -> z_axis(); break; 
        default: return; 
    }
    axi -> ax -> label(tlt);
    axi -> ax -> label_font_size(axi -> axis_size);
    if (axi -> logarithm){axi -> ax -> scale(matplot::axis_type::axis_scale::log);}
}

void visualbase::__sort__(std::vector<double>* vec){
    while (true){
        bool brk = true;
        for (size_t x(0); x < vec -> size()-1; ++x){
            double l1 = vec -> at(x);
            double l2 = vec -> at(x+1);
            if (l1 < l2){continue;} 
            (*vec)[x]   = l2; 
            (*vec)[x+1] = l1;  
            brk = false; 
        }
        if (!brk){continue;}
        break;
    }
}

double visualbase::__sum_w2__(std::vector<double>* vec){
    double out = 0;
    for (size_t x(0); x < vec -> size(); ++x){out += vec -> at(x) * vec -> at(x);}
    return out; 
}

double visualbase::__sum_w__(std::vector<double>* vec){
    double out = 0;
    for (size_t x(0); x < vec -> size(); ++x){out += vec -> at(x);}
    return out; 
}


void visualbase::__add_data__(axial_enum ax_, double v, double w){
    axial_t* ac = nullptr;
    switch (ax_){
        case axial_enum::x: ac = this -> axial[ax_]; break; 
        case axial_enum::y: ac = this -> axial[ax_]; break; 
        case axial_enum::z: ac = this -> axial[ax_]; break; 
        default: return; 
    }
    if (!ac){return;}
    ac -> data.push_back(new point_t(v, w)); 
}

void visualbase::__add_data__(axial_enum ax_, std::string v, double w){
    axial_t* ac = nullptr;
    switch (ax_){
        case axial_enum::x: ac = this -> axial[ax_]; break; 
        case axial_enum::y: ac = this -> axial[ax_]; break; 
        case axial_enum::z: ac = this -> axial[ax_]; break; 
        default: return; 
    }
    if (!ac){return;}
    if (!ac -> label.count(v)){ac -> label[v] = ac -> label.size();}

    int idx = ac -> label[v];
    if (ac -> data.size() <= idx){ac -> data.push_back(new point_t());}
    ac -> data[idx] -> data   -> push_back(double(idx)); 
    ac -> data[idx] -> weight -> push_back(w); 
}

void visualbase::__add_data__(axial_enum ax_, std::vector<double>* v, std::vector<double>* w){
    axial_t* ac = nullptr;
    switch (ax_){
        case axial_enum::x: ac = this -> axial[ax_]; break; 
        case axial_enum::y: ac = this -> axial[ax_]; break; 
        case axial_enum::z: ac = this -> axial[ax_]; break; 
        default: return; 
    }
    if (!ac){return;}
    ac -> data.push_back(new point_t(v, w)); 
}

void visualbase::__add_data__(axial_enum ax_, std::vector<std::string>* v, std::vector<double>* w){
    for (size_t x(0); x < v -> size(); ++x){ this -> __add_data__(ax_, v -> at(x), w -> at(x)); }
}

