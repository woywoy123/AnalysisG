#include <visual/base.h>

axial_t* visualbase::protection(axial_enum ax_, std::string key, std::string msg){
    axial_t* cx = nullptr; 
    switch (ax_){
        case axial_enum::x: cx = this -> axial[ax_]; break;
        case axial_enum::y: cx = this -> axial[ax_]; break;
        case axial_enum::z: cx = this -> axial[ax_]; break;
        default: break;
    }
    if (cx){return cx;}
    this -> warning("Invalid Assignment " + key + ": " + msg);
    return nullptr; 
}

void visualbase::vx_data(std::tuple<double, double>* vals, visualbase* obj){
    obj -> __add_data__(axial_enum::x, std::get<0>(*vals), std::get<1>(*vals)); 
}

void visualbase::sx_data(std::tuple<std::string, double>* vals, visualbase* obj){
    obj -> __add_data__(axial_enum::x, std::get<0>(*vals), std::get<1>(*vals)); 
}


void visualbase::vx_datas(std::tuple<std::vector<double>*, std::vector<double>*>* vals, visualbase* obj){
    obj -> __add_data__(axial_enum::x, std::get<0>(*vals), std::get<1>(*vals)); 
}

void visualbase::sx_datas(std::tuple<std::vector<std::string>*, std::vector<double>*>* vals, visualbase* obj){
    obj -> __add_data__(axial_enum::x, std::get<0>(*vals), std::get<1>(*vals)); 
}





void visualbase::set_xbins(int* v, visualbase* o){
    axial_t* cf = o -> protection(axial_enum::x, "xBins", "Undefined"); 
    if (!cf){return;}
    cf -> bins = *v; 
}

void visualbase::set_xmin( float* v, visualbase* o){
    axial_t* cf = o -> protection(axial_enum::x, "xMin", "Undefined"); 
    if (!cf){return;}
    cf -> min = *v; 
}

void visualbase::set_xmax( float* v, visualbase* o){
    axial_t* cf = o -> protection(axial_enum::x, "xMax", "Undefined"); 
    if (!cf){return;}
    cf -> max = *v; 
}

void visualbase::set_xstep(float* v, visualbase* o){
    axial_t* cf = o -> protection(axial_enum::x, "xStep", "Undefined"); 
    if (!cf){return;}
    cf -> step = *v; 
}

void visualbase::set_xtitle_size(float* v, visualbase* o){
    axial_t* cf = o -> protection(axial_enum::x, "xTitleSize", "Undefined"); 
    if (!cf){return;}
    cf -> axis_size = *v; 
}

void visualbase::set_xfont_size(float* v, visualbase* o){
    axial_t* cf = o -> protection(axial_enum::x, "xFontSize", "Undefined"); 
    if (!cf){return;}
    cf -> font_size = *v; 
}

void visualbase::set_xscaling(float* v, visualbase* o){
    axial_t* cf = o -> protection(axial_enum::x, "xScaling", "Undefined"); 
    if (!cf){return;}
    cf -> scaling = *v; 
}

void visualbase::set_xlogarithm(bool* v, visualbase* o){
    axial_t* cf = o -> protection(axial_enum::x, "xLogarithm", "Undefined"); 
    if (!cf){return;}
    cf -> logarithm = *v; 
}

void visualbase::set_xtitle(std::string* v, visualbase* o){
    axial_t* cf = o -> protection(axial_enum::x, "xTitle", "Undefined"); 
    if (!cf){return;}
    cf -> title = *v; 
}

void visualbase::set_xoverflow(std::string* v, visualbase* o){
    axial_t* cf = o -> protection(axial_enum::x, "xOverflow", "Undefined"); 
    if (!cf){return;}
    cf -> overflow = flow_mode(v); 
}

void visualbase::set_xunderflow(std::string* v, visualbase* o){
    axial_t* cf = o -> protection(axial_enum::x, "xUnderflow", "Undefined"); 
    if (!cf){return;}
    cf -> underflow = flow_mode(v); 
}





void visualbase::vy_data(std::tuple<double, double>* vals, visualbase* obj){
    obj -> __add_data__(axial_enum::y, std::get<0>(*vals), std::get<1>(*vals)); 
}

void visualbase::sy_data(std::tuple<std::string, double>* vals, visualbase* obj){
    obj -> __add_data__(axial_enum::y, std::get<0>(*vals), std::get<1>(*vals)); 
}


void visualbase::vy_datas(std::tuple<std::vector<double>*, std::vector<double>*>* vals, visualbase* obj){
    obj -> __add_data__(axial_enum::y, std::get<0>(*vals), std::get<1>(*vals)); 
}

void visualbase::sy_datas(std::tuple<std::vector<std::string>*, std::vector<double>*>* vals, visualbase* obj){
    obj -> __add_data__(axial_enum::y, std::get<0>(*vals), std::get<1>(*vals)); 
}


void visualbase::set_ybins(int* v, visualbase* o){
    axial_t* cf = o -> protection(axial_enum::y, "yBins", "Undefined"); 
    if (!cf){return;}
    cf -> bins = *v; 
}

void visualbase::set_ymin( float* v, visualbase* o){
    axial_t* cf = o -> protection(axial_enum::y, "yMin", "Undefined"); 
    if (!cf){return;}
    cf -> min = *v; 
}

void visualbase::set_ymax( float* v, visualbase* o){
    axial_t* cf = o -> protection(axial_enum::y, "yMax", "Undefined"); 
    if (!cf){return;}
    cf -> max = *v; 
}

void visualbase::set_ystep(float* v, visualbase* o){
    axial_t* cf = o -> protection(axial_enum::y, "yStep", "Undefined"); 
    if (!cf){return;}
    cf -> step = *v; 
}

void visualbase::set_ytitle_size(float* v, visualbase* o){
    axial_t* cf = o -> protection(axial_enum::y, "yTitleSize", "Undefined"); 
    if (!cf){return;}
    cf -> axis_size = *v; 
}

void visualbase::set_yfont_size(float* v, visualbase* o){
    axial_t* cf = o -> protection(axial_enum::y, "yFontSize", "Undefined"); 
    if (!cf){return;}
    cf -> font_size = *v; 
}

void visualbase::set_yscaling(float* v, visualbase* o){
    axial_t* cf = o -> protection(axial_enum::y, "yScaling", "Undefined"); 
    if (!cf){return;}
    cf -> scaling = *v; 
}

void visualbase::set_ylogarithm(bool* v, visualbase* o){
    axial_t* cf = o -> protection(axial_enum::y, "yLogarithm", "Undefined"); 
    if (!cf){return;}
    cf -> logarithm = *v; 
}

void visualbase::set_ytitle(std::string* v, visualbase* o){
    axial_t* cf = o -> protection(axial_enum::y, "yTitle", "Undefined"); 
    if (!cf){return;}
    cf -> title = *v; 
}

void visualbase::set_yoverflow(std::string* v, visualbase* o){
    axial_t* cf = o -> protection(axial_enum::y, "yOverflow", "Undefined"); 
    if (!cf){return;}
    cf -> overflow = flow_mode(v); 
}

void visualbase::set_yunderflow(std::string* v, visualbase* o){
    axial_t* cf = o -> protection(axial_enum::y, "yUnderflow", "Undefined"); 
    if (!cf){return;}
    cf -> underflow = flow_mode(v); 
}



