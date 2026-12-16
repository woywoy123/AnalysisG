#include <dtypes/pairing.h>
#include <dtypes/scratch.h>
#include <dtypes/rank.h>

std::vector<rank_t*>* getData(std::map<std::string, data_t*>* rd, long* rl){
    if (!rd || *rl <= 0){return nullptr;}

    scratch_t sch; 
    std::map<std::string, data_t*>::iterator itr = rd -> begin();
    for (; itr != rd -> end(); ++itr){
        data_t*     dt = itr -> second;
        std::string sx = itr -> first; 
        sx = tools::get_splits(&sx, "."); 

        if      (sx == "dsid"           ){sch.assign(&sch.dsid  , sx, dt, &sch.dint[sx]);}
        else if (sx == "ntops_tru"      ){sch.assign(&sch.ntruth, sx, dt, &sch.dint[sx]);}
        else if (sx == "ntops_prd"      ){sch.assign(&sch.npred , sx, dt, &sch.dint[sx]);}
        else if (sx == "ntops_scores"   ){sch.assign(&sch.mlp   , sx, dt, &sch.dvf[sx]);}

        else if (sx == "particle_chn"   ){sch.assign(&sch.particle_chn   , sx, dt, &sch.dvint[sx]);}
        else if (sx == "particle_energy"){sch.assign(&sch.particle_energy, sx, dt, &sch.dvd[sx]);}
        else if (sx == "particle_eta"   ){sch.assign(&sch.particle_eta   , sx, dt, &sch.dvd[sx]);}
        else if (sx == "particle_phi"   ){sch.assign(&sch.particle_phi   , sx, dt, &sch.dvd[sx]);}
        else if (sx == "particle_pt"    ){sch.assign(&sch.particle_pt    , sx, dt, &sch.dvd[sx]);}

        else if (sx == "tops_nom_chn"   ){sch.assign(&sch.tops_nom_chn   , sx, dt, &sch.dvint[sx]);}
        else if (sx == "tops_nom_score" ){sch.assign(&sch.tops_nom_score , sx, dt, &sch.dvf[sx]);}
        else if (sx == "tops_nom_mass"  ){sch.assign(&sch.tops_nom_mass  , sx, dt, &sch.dvd[sx]);}
        else if (sx == "tops_nom_eta"   ){sch.assign(&sch.tops_nom_eta   , sx, dt, &sch.dvd[sx]);}
        else if (sx == "tops_nom_phi"   ){sch.assign(&sch.tops_nom_phi   , sx, dt, &sch.dvd[sx]);}
        else if (sx == "tops_nom_pt"    ){sch.assign(&sch.tops_nom_pt    , sx, dt, &sch.dvd[sx]);}

        else if (sx == "tops_pr_chn"    ){sch.assign(&sch.tops_pr_chn   , sx, dt, &sch.dvint[sx]);}
        else if (sx == "tops_pr_score"  ){sch.assign(&sch.tops_pr_score , sx, dt, &sch.dvf[sx]);}
        else if (sx == "tops_pr_mass"   ){sch.assign(&sch.tops_pr_mass  , sx, dt, &sch.dvd[sx]);}
        else if (sx == "tops_pr_eta"    ){sch.assign(&sch.tops_pr_eta   , sx, dt, &sch.dvd[sx]);}
        else if (sx == "tops_pr_phi"    ){sch.assign(&sch.tops_pr_phi   , sx, dt, &sch.dvd[sx]);}
        else if (sx == "tops_pr_pt"     ){sch.assign(&sch.tops_pr_pt    , sx, dt, &sch.dvd[sx]);}

        else if (sx == "tops_upr_chn"   ){sch.assign(&sch.tops_upr_chn   , sx, dt, &sch.dvint[sx]);}
        else if (sx == "tops_upr_score" ){sch.assign(&sch.tops_upr_score , sx, dt, &sch.dvf[sx]);}
        else if (sx == "tops_upr_mass"  ){sch.assign(&sch.tops_upr_mass  , sx, dt, &sch.dvd[sx]);}
        else if (sx == "tops_upr_eta"   ){sch.assign(&sch.tops_upr_eta   , sx, dt, &sch.dvd[sx]);}
        else if (sx == "tops_upr_phi"   ){sch.assign(&sch.tops_upr_phi   , sx, dt, &sch.dvd[sx]);}
        else if (sx == "tops_upr_pt"    ){sch.assign(&sch.tops_upr_pt    , sx, dt, &sch.dvd[sx]);}

        else if (sx == "tops_truth_chn" ){sch.assign(&sch.tops_truth_chn   , sx, dt, &sch.dvint[sx]);}
        else if (sx == "tops_truth_mass"){sch.assign(&sch.tops_truth_mass  , sx, dt, &sch.dvd[sx]);}
        else if (sx == "tops_truth_eta" ){sch.assign(&sch.tops_truth_eta   , sx, dt, &sch.dvd[sx]);}
        else if (sx == "tops_truth_phi" ){sch.assign(&sch.tops_truth_phi   , sx, dt, &sch.dvd[sx]);}
        else if (sx == "tops_truth_pt"  ){sch.assign(&sch.tops_truth_pt    , sx, dt, &sch.dvd[sx]);}
    }
 
    *rl = 0;  
    bool run = true;
    std::vector<rank_t*>* out = new std::vector<rank_t*>(); 
    while (run){ 
        run *= sch.update(&sch.dint);  
        run *= sch.update(&sch.dvint);  
        run *= sch.update(&sch.dvf);  
        run *= sch.update(&sch.dvd);  

        rank_t* rbk = sch.build(); 
        rbk -> idx = *rl; 
        rbk -> prd = process_mode(nullptr, &rbk -> dsid); 
        out -> push_back(rbk);   
        (*rl)++; 
    }
    return out; 
}


