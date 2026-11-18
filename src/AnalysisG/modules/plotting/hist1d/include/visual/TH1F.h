#ifndef VISUAL_TH1F_H
#define VISUAL_TH1F_H

#include <visual/base.h>

class th1f: public visualbase
{
    public:
        th1f();
        ~th1f() override;

        void compile()       override; 
        bool verify_params() override;
        void __category__(axial_t* axi); 

//        void __set_bin_content__(int bin, double val);
//        void __set_bin_error__(  int bin, double err);
//        void __get_bin_edges__(  std::vector<th1f*>* list); 

        th1f  operator + (const th1f& other);
        th1f& operator +=(const th1f& other);

        th1f*             Histogram  = nullptr;
        std::vector<th1f> Histograms = {};

        std::string HistFill  = "fill";  
        std::string Overflow  = "sum"; 
        std::string Underflow = "sum"; 
        std::string Binning   = "fixed"; 
        std::string Density   = "none"; 

        bool Stacked    = false;
        float LineWidth = 0.1;

    private:
        axial_t* x_axis          = nullptr;
        axial_t* y_axis          = nullptr; 
        matplot::histogram* hist = nullptr; 

        bool verify_normalize();
        bool verify_underflow(); 
        bool verify_overflow();
        bool verify_binning(); 
        bool verify_step(); 





}; 

#endif 
