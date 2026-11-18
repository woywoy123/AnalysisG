#include <visual/base.h>

visualbase::visualbase(){
    this -> visual   = new visual_t();
    this -> cosmetic = new cosmetic_t();

    this -> vxData.set_object(this);
    this -> vxData.set_setter(this -> vx_data);

    this -> sxData.set_object(this);
    this -> sxData.set_setter(this -> sx_data);

    this -> vyData.set_object(this);
    this -> vyData.set_setter(this -> vy_data);

    this -> syData.set_object(this);
    this -> syData.set_setter(this -> sy_data);

    this -> vyDatas.set_object(this);
    this -> vyDatas.set_setter(this -> vy_datas);

    this -> syDatas.set_object(this);
    this -> syDatas.set_setter(this -> sy_datas);

    this -> vxDatas.set_object(this);
    this -> vxDatas.set_setter(this -> vx_datas);

    this -> sxDatas.set_object(this);
    this -> sxDatas.set_setter(this -> sx_datas);


    this -> xBins.set_object(this);
    this -> xBins.set_setter(this -> set_xbins);
    
    this -> xMin.set_object(this);
    this -> xMin.set_setter(this -> set_xmin);
    
    this -> xMax.set_object(this);
    this -> xMax.set_setter(this -> set_xmax);

    this -> xStep.set_object(this);
    this -> xStep.set_setter(this -> set_xstep);

    this -> xTitleSize.set_object(this);
    this -> xTitleSize.set_setter(this -> set_xtitle_size);

    this -> xFontSize.set_object(this);
    this -> xFontSize.set_setter(this -> set_xfont_size);

    this -> xScaling.set_object(this);
    this -> xScaling.set_setter(this -> set_xscaling);

    this -> xLogarithm.set_object(this);
    this -> xLogarithm.set_setter(this -> set_xlogarithm);

    this -> xTitle.set_object(this);
    this -> xTitle.set_setter(this -> set_xtitle);

    this -> xOverflow.set_object(this);
    this -> xOverflow.set_setter(this -> set_xoverflow);

    this -> xUnderflow.set_object(this);
    this -> xUnderflow.set_setter(this -> set_xunderflow);


    this -> yBins.set_object(this);
    this -> yBins.set_setter(this -> set_ybins);
    
    this -> yMin.set_object(this);
    this -> yMin.set_setter(this -> set_ymin);
    
    this -> yMax.set_object(this);
    this -> yMax.set_setter(this -> set_ymax);

    this -> yStep.set_object(this);
    this -> yStep.set_setter(this -> set_ystep);

    this -> yTitleSize.set_object(this);
    this -> yTitleSize.set_setter(this -> set_ytitle_size);

    this -> yFontSize.set_object(this);
    this -> yFontSize.set_setter(this -> set_yfont_size);

    this -> yScaling.set_object(this);
    this -> yScaling.set_setter(this -> set_yscaling);

    this -> yLogarithm.set_object(this);
    this -> yLogarithm.set_setter(this -> set_ylogarithm);

    this -> yTitle.set_object(this);
    this -> yTitle.set_setter(this -> set_ytitle);

    this -> yOverflow.set_object(this);
    this -> yOverflow.set_setter(this -> set_yoverflow);

    this -> yUnderflow.set_object(this);
    this -> yUnderflow.set_setter(this -> set_yunderflow);


}

visualbase::~visualbase(){
    this -> pflush(&this -> visual);
    this -> pflush(&this -> cosmetic);
}

std::string visualbase::build_path(){
    std::string path = this -> visual -> directory;
    if (!this -> ends_with(&path, "/")){path += "/";}
    this -> create_path(path);
    this -> create_path(path + "raw/");
    path += this -> visual -> file_name;
    path += this -> visual -> extension;
    return path;
}


