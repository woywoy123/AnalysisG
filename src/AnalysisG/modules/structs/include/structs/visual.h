#ifndef VISUAL_STRUCTS_H
#define VISUAL_STRUCTS_H

#include <structs/switchboards.h>
#include <vector>

namespace matplot {
    class axis_type; 
}


struct point_t {

    point_t();
    point_t(double v, double t); 
    point_t(std::vector<double>* v, std::vector<double>* t);
    ~point_t(); 

    std::vector<double>* weight = nullptr; 
    std::vector<double>* data   = nullptr; 
    double  dx = 0;
    size_t idx = 0; 
}; 

struct axial_t {
    axial_t();
    axial_t(axial_enum axi);
    ~axial_t(); 

    std::vector<double>        ticks = {}; 
    std::vector<point_t*>      data  = {};
    std::map<std::string, int> label = {}; 

    float min       = -1.0; 
    float max       = -1.0; 
    float step      = -1.0; 
    float scaling   = -1.0;
    float cap_size  = -1.0; 
    float axis_size = -1.0; 
    float font_size = 10.0; 

    int   bins      = -1.0; 
    bool  logarithm = false; 

    std::string       title = ""; 
    matplot::axis_type*  ax = nullptr; 
    axial_enum          dim = axial_enum::invalid; 
    flow_enum      overflow = flow_enum::none; 
    flow_enum     underflow = flow_enum::none; 
    binning_enum    binning = binning_enum::automatic; 
}; 

struct visual_t {
    std::string file_name = "untitled"; 
    std::string directory = "./Figures";
    std::string extension = ".pdf"; 
    std::string Legend    = "";

    bool auto_scaling  = true;
    bool apply_scaling = false;
    bool error_bars    = false;
    bool show_count    = false;
    bool show_legend   = true;
    bool latex         = true; 
    int  dpi           = 400;

    flow_enum    overflow; 
    flow_enum    underflow; 
    normal_enum  normalize; 
    binning_enum binning;
};

struct cosmetic_t {
    std::string title      = "untitled"; 
    std::string style      = "ROOT";
    std::string color      = "b"; 
    std::string line_style = "-";
    std::string hatch      = "";
    std::string marker     = "."; 

    float legend_size = 10.0;
    float font_size   = 10.0; 
    float alpha       = 0.4;
}; 

#endif
