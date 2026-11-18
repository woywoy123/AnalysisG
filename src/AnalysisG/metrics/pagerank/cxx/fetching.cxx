#include <metrics/fetching.h>
#include <metrics/filtering.h>
#include <visual/TH1F.h>
#include <utils/base.h>
#include <cmath>

fetching::fetching(){}
fetching::~fetching(){
    this -> params.mrkn.clear();
    this -> params.modes.clear();
    this -> params.figures.clear();
    group_k* grk = &this -> params.grps; 

    std::map<std::string, long>::iterator itr = grk -> index.begin();
    for (; itr != grk -> index.end(); ++itr){
        grk -> dset[itr -> second].clear(); 
    }
    grk -> dset = {}; 
    grk -> index.clear(); 
}

void fetching::set_figures(std::vector<std::string>* ipt){
    for (size_t x(0); x < ipt -> size(); ++x){
        this -> params.figures[figure_mode(&ipt -> at(x))] = true;
    }
}

void fetching::set_modes(std::vector<std::string>* ipt){
    for (size_t x(0);x < ipt -> size(); ++x){
        this -> params.modes[model_mode(&ipt -> at(x))] = true;
    }
}

void fetching::set_model(std::string mrk, std::vector<std::string> ipt){
    int ep = 0;
    int kf = 0;
    this -> params.mrkn.push_back(mrk); 
    for (size_t x(0); x < ipt.size(); ++x){
        std::string pex = ipt[x]; 
        std::vector<std::string> vxc = this -> split(pex, "/"); 
        for (size_t t(0); t < vxc.size(); ++t){ 
            if (this -> has_string(&vxc[t], "epoch-")){ep = this -> extract_int(vxc[t]);}
            if (this -> has_string(&vxc[t], "k-"    )){kf = this -> extract_int(vxc[t]);}
        }
        if (ep > this -> params.epochs){this -> params.epochs = ep;}
        if (kf > this -> params.kfolds){this -> params.kfolds = kf;}
    }
}

void fetching::organize(){
    auto lamb =[this](
        mode_enum mdn, std::string mrk, std::string ep, std::string kf, std::string key
    ) -> linking_t* {
        if (!this -> params.modes[mdn]){return nullptr;}
        std::string mdx = model_mode(mdn); 
        std::string ts = this -> params.output + "/" + mrk;
        ts += "/" + ep + "/" + kf + "/" + mdx + ".root"; 
        ts = this -> format(&ts, "/"); 
        if (!this -> is_file(ts)){return nullptr;}
        linking_t* lx = new linking_t();
        lx -> key  = key; 
        lx -> path = ts;
        return lx;
    }; 

    group_k* grx = &this -> params.grps; 
    for (int ep(0); ep < this -> params.epochs; ++ep){
        std::string epc = "epoch-" + this -> to_string(ep + 1);

        for (size_t x(0); x < this -> params.mrkn.size(); ++x){
            std::string mrk = this -> params.mrkn[x]; 

            for (int kf(0); kf < this -> params.kfolds; ++kf){
                std::string kfl = "k-" + this -> to_string(kf + 1); 
                
                std::string key = mrk + "." + epc + "." + kfl; 
                grx -> index[key] = long(grx -> dset.size()); 
                grx -> dset.push_back(info_k()); 
                
                info_k* ifx = &grx -> dset[ grx -> index[key] ]; 
                ifx -> train = lamb(mode_enum::training  , mrk, epc, kfl, key); 
                ifx -> is_file  = (ifx -> train); 

                ifx -> valid = lamb(mode_enum::validation, mrk, epc, kfl, key);
                ifx -> is_file += (ifx -> valid);

                ifx -> eval  = lamb(mode_enum::evaluation, mrk, epc, kfl, key);
                ifx -> is_file += (ifx -> eval);
            }
        }
    }
}

void fetching::reference(info_k* lnk){
    linking_t* ptx = (lnk -> valid) ? lnk -> valid : lnk -> train;
    if (!ptx){ptx = lnk -> eval;}
    if (!ptx){return;}

    th1f* topx       = new th1f(); 
    //topx -> Title   = "Truth Top Mass Distribution by Process (Stacked)";
    topx -> xTitle    = "Invariant Mass of Truth Tops (GeV)";
    topx -> yTitle    = "Tops / (<units> GeV)";

    std::map<std::string, std::tuple<std::vector<std::string>*, std::vector<double>* >> data;
    std::map<process_t, std::vector<rank_t*>>::iterator itx = ptx -> raw.begin(); 
    for (; itx != ptx -> raw.end(); ++itx){
        std::string prc = process_group(itx -> first);
        if (!data.count(prc)){data[prc] = {new std::vector<std::string>(), new std::vector<double>()};}

        std::vector<rank_t*> dx = itx -> second; 
        for (size_t x(0); x < dx.size(); ++x){
            for (size_t y(0); y < dx[x] -> truth.size(); ++y){
                std::get<0>(data[prc]) -> push_back(prc); 
                std::get<1>(data[prc]) -> push_back(dx[x] -> mlp[3]);
            }
        }
    }
    topx -> compile();  


    //tptr -> xBins     = 100;
    //tptr -> xMin      = 0;
    //tptr -> xMax      = 400;
    //tptr -> xStep     = 40; 
    //tptr -> Stacked   = true;
    //tptr -> ErrorBars = true;
    //tptr -> ShowCount = true;
    //tptr -> Filename  = "truth_tops_stacked";
    //tptr -> Extension = "png";

    //std::vector<double> had_bins(50, 0.0);
    //std::vector<double> lep_bins(50, 0.0);

    //std::map<process_t, std::vector<rank_t*>>::iterator itx = ptx -> raw.begin(); 
    //for (; itx != ptx -> raw.end(); ++itx){
    //    th1f hx;
    //    th1f* hptr = &hx;
    //    hptr -> Title = process_string(itx -> first);
    //    std::vector<rank_t*> dx = itx -> second; 
    //    for (size_t x(0); x < dx.size(); ++x){
    //        for (size_t y(0); y < dx[x] -> truth.size(); ++y){
    //            if (dx[x] -> truth[y].mass > 1000.0){decode_ranking(&dx[x] -> truth[y]);}
    //            double m = dx[x] -> truth[y].mass;
    //            hptr -> xData.push_back(m);
    //            if (m >= 100.0 && m < 300.0){
    //                int b = int((m - 100.0) / 4.0);
    //                if (b >= 0 && b < 50){
    //                    if (dx[x] -> truth[y].chn < 0){had_bins[size_t(b)] += 1.0;}
    //                    else if (dx[x] -> truth[y].chn > 0){lep_bins[size_t(b)] += 1.0;}
    //                }
    //            }
    //        }
    //    }
    //    if (!hptr -> xData.size()){continue;}
    //    (*tptr) += (*hptr);
    //}
    //tptr -> compile();  

    //th1f tx_ov = *tptr;
    //th1f* ovptr = &tx_ov;
    //ovptr -> Title     = "Truth Top Mass Distribution by Process (Non-Stacked)";
    //ovptr -> Stacked   = false;
    //ovptr -> Alpha     = 0.35f;
    //ovptr -> ErrorBars = true;
    //ovptr -> Filename  = "truth_tops_overlap";
    //ovptr -> Extension = "png";
    //ovptr -> compile();

    //th1f h_had;
    //th1f* had_ptr = &h_had;
    //had_ptr -> Title = "Hadronic Truth Tops (Custom Bins)";
    //had_ptr -> Color = "dodgerblue";
    //had_ptr -> xMin  = 100;
    //had_ptr -> xMax  = 300;
    //had_ptr -> xBins = 50;

    //th1f h_lep;
    //th1f* lep_ptr = &h_lep;
    //lep_ptr -> Title = "Leptonic Truth Tops (Custom Bins)";
    //lep_ptr -> Color = "crimson";
    //lep_ptr -> xMin  = 100;
    //lep_ptr -> xMax  = 300;
    //lep_ptr -> xBins = 50;

    //for (size_t b(0); b < 50; ++b){
    //    had_ptr -> set_bin_content(int(b), had_bins[b]);
    //    had_ptr -> set_bin_error(int(b), std::sqrt(had_bins[b]));
    //    lep_ptr -> set_bin_content(int(b), lep_bins[b]);
    //    lep_ptr -> set_bin_error(int(b), std::sqrt(lep_bins[b]));
    //}

    //th1f tx_ch = (*had_ptr) + (*lep_ptr);
    //th1f* chptr = &tx_ch;
    //chptr -> Title     = "Truth Top Mass by Decay Channel (H1 + H2, Custom Bins)";
    //chptr -> xTitle    = "Invariant Mass of Truth Tops (GeV)";
    //chptr -> yTitle    = "Tops / (<units> GeV)";
    //chptr -> xMin      = 100;
    //chptr -> xMax      = 300;
    //chptr -> xBins     = 50;
    //chptr -> xStep     = 20;
    //chptr -> Stacked   = false;
    //chptr -> Alpha     = 0.45f;
    //chptr -> ErrorBars = true;
    //chptr -> ShowCount = true;
    //chptr -> Filename  = "truth_tops_channels_custom";
    //chptr -> Extension = "png";
    //chptr -> compile();
}




