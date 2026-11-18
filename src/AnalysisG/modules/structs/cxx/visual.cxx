#include <structs/visual.h>
#include <tools/tools.h>

point_t::point_t(){
    this -> weight = new std::vector<double>(); 
    this -> data   = new std::vector<double>();     
}

point_t::point_t(std::vector<double>* v, std::vector<double>* t){
    this -> weight = new std::vector<double>(*t); 
    this -> data   = new std::vector<double>(*v);     
}

point_t::point_t(double v, double t) : point_t() {
    this -> weight -> push_back(t);
    this -> data   -> push_back(v);     
}

point_t::~point_t(){
    tools::pflush(&this -> weight);
    tools::pflush(&this -> data); 
}

axial_t::axial_t(){}
axial_t::axial_t(axial_enum axi){
    this -> dim = axi;
    this -> title = enums_to_string(axi);
}

axial_t::~axial_t(){
    tools::vflush(&this -> data); 
}
