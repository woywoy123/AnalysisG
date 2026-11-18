#ifndef VISUAL_BASE_H
#define VISUAL_BASE_H

#include <notification/notification.h>
#include <structs/property.h>
#include <tools/merge_cast.h>
#include <structs/visual.h>

#include <matplot/matplot.h>
#include <tools/tools.h>
#include <tuple>

class visualbase: 
    public tools, 
    public notification
{
    public:
        visualbase(); 
        virtual ~visualbase(); 
        virtual bool init(); 
        virtual void compile(); 
        virtual bool verify_params();
        std::string build_path(); 

        // adding data by element 
        cproperty<std::tuple< double     , double >, visualbase> vxData; 
        cproperty<std::tuple< std::string, double >, visualbase> sxData; 

        cproperty<std::tuple< double     , double >, visualbase> vyData; 
        cproperty<std::tuple< std::string, double >, visualbase> syData; 
 
        // adding data as vector 
        cproperty<std::tuple< std::vector<double>*     , std::vector<double>* >, visualbase> vxDatas; 
        cproperty<std::tuple< std::vector<std::string>*, std::vector<double>* >, visualbase> sxDatas; 

        cproperty<std::tuple< std::vector<double>*     , std::vector<double>* >, visualbase> vyDatas; 
        cproperty<std::tuple< std::vector<std::string>*, std::vector<double>* >, visualbase> syDatas; 

        // ----- limit Cosmetics ----- //
        // .... x-axis
        cproperty<int  , visualbase> xBins;
        cproperty<float, visualbase> xMin;
        cproperty<float, visualbase> xMax;
        cproperty<float, visualbase> xStep; 

        cproperty<float, visualbase> xTitleSize; 
        cproperty<float, visualbase> xFontSize;
        cproperty<float, visualbase> xScaling;
        cproperty<bool , visualbase> xLogarithm;

        cproperty<std::string, visualbase> xTitle; 
        cproperty<std::string, visualbase> xOverflow;
        cproperty<std::string, visualbase> xUnderflow;

        // .... y-axis
        cproperty<int  , visualbase> yBins;
        cproperty<float, visualbase> yMin;
        cproperty<float, visualbase> yMax;
        cproperty<float, visualbase> yStep; 

        cproperty<float, visualbase> yTitleSize; // title size of axis e.g. Mass of XYZ
        cproperty<float, visualbase> yFontSize;  // font size of numbers of axis
        cproperty<float, visualbase> yScaling;
        cproperty<bool , visualbase> yLogarithm;

        cproperty<std::string, visualbase> yTitle; 
        cproperty<std::string, visualbase> yOverflow;
        cproperty<std::string, visualbase> yUnderflow;


        std::vector<std::string> Colors  = {};
        std::vector<std::string> Legends = {};

        float CrossSection         = -1;
        float IntegratedLuminosity = 140.1;

        visual_t*     visual = nullptr;
        cosmetic_t* cosmetic = nullptr; 
        
        matplot::axes_type*    fax = nullptr; 
        matplot::figure_handle fig = nullptr;
        std::map<axial_enum, axial_t*> axial = {};  

        double __sum_w2__(std::vector<double>* vec);
        double __sum_w__(std::vector<double>* vec);

        void __sort__( std::vector<double>* vec); 
        void __units__(std::string* stx, axial_t* axi, int prec);

        void __axis__( axial_t* axi); 
        void __ticks__(axial_t* axi);

        void __add_data__(axial_enum ax_, double v     , double w = 1.0); 
        void __add_data__(axial_enum ax_, std::string v, double w = 1.0);

        void __add_data__(axial_enum ax_, std::vector<double>*      v, std::vector<double>* w = nullptr); 
        void __add_data__(axial_enum ax_, std::vector<std::string>* v, std::vector<double>* w = nullptr); 

    private:
        axial_t* protection(axial_enum ax_, std::string key, std::string msg); 

        void static vx_data(std::tuple<double     , double>*, visualbase*); 
        void static sx_data(std::tuple<std::string, double>*, visualbase*); 

        void static vx_datas(std::tuple<std::vector<double>*     , std::vector<double>*>*, visualbase*); 
        void static sx_datas(std::tuple<std::vector<std::string>*, std::vector<double>*>*, visualbase*); 

        void static set_xbins(int*  , visualbase*); 
        void static set_xmin( float*, visualbase*);
        void static set_xmax( float*, visualbase*);
        void static set_xstep(float*, visualbase*);

        void static set_xtitle_size(float*, visualbase*);
        void static set_xfont_size( float*, visualbase*);
        void static set_xscaling(   float*, visualbase*);
        
        void static set_xlogarithm( bool*, visualbase*);
        void static set_xtitle(   std::string*, visualbase*);

        void static set_xoverflow(std::string*, visualbase*);
        void static set_xunderflow(std::string*, visualbase*);


        void static vy_data(std::tuple<double     , double>*, visualbase*); 
        void static sy_data(std::tuple<std::string, double>*, visualbase*); 

        void static vy_datas(std::tuple<std::vector<double>*     , std::vector<double>*>*, visualbase*); 
        void static sy_datas(std::tuple<std::vector<std::string>*, std::vector<double>*>*, visualbase*); 

        void static set_ybins(int*  , visualbase*); 
        void static set_ymin( float*, visualbase*);
        void static set_ymax( float*, visualbase*);
        void static set_ystep(float*, visualbase*);

        void static set_ytitle_size(float*, visualbase*);
        void static set_yfont_size( float*, visualbase*);
        void static set_yscaling(   float*, visualbase*);
        
        void static set_ylogarithm( bool*, visualbase*);
        void static set_ytitle(   std::string*, visualbase*);

        void static set_yoverflow(std::string*, visualbase*);
        void static set_yunderflow(std::string*, visualbase*);










}; 

#endif 




