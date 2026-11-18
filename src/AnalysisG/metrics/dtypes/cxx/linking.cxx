#include <dtypes/linking.h>
#include <tools/tools.h>
#include <string>

scratch_t::scratch_t(){}
scratch_t::~scratch_t(){
    tools::mflush(&this -> dint);
    tools::mflush(&this -> dvint);
    tools::mflush(&this -> dvf);
    tools::mflush(&this -> dvd); 
}

rank_t* scratch_t::build(){
    auto lamb =[this] (
        pairing_r<std::vector<float>>*  score,  pairing_r<std::vector<int>>* chn, 
        pairing_r<std::vector<double>>* mass,   pairing_r<std::vector<double>>* eta,
        pairing_r<std::vector<double>>* phi,    pairing_r<std::vector<double>>* pt, 
        pairing_r<std::vector<double>>* energy
    ) -> std::vector<prc_t> {
        std::vector<prc_t> out; 
        for (size_t x(0); x < eta -> data_r.size(); ++x){
            out.push_back(prc_t()); 
            prc_t* xp    = &out[x]; 
            xp -> eta    = eta   -> data_r[x]; 
            xp -> phi    = phi   -> data_r[x]; 
            xp -> pt     = pt    -> data_r[x]; 
            xp -> chn    = chn   -> data_r[x]; 
            if (energy){xp -> energy = energy -> data_r[x];}
            if (mass){  xp -> mass   = mass   -> data_r[x];}
            if (score){ xp -> score  = score  -> data_r[x];}
        }
        return out; 
    }; 

    rank_t* rkn = new rank_t();
    rkn -> dsid   = this -> dsid   -> data_r;     
    rkn -> ntruth = this -> ntruth -> data_r; 
    rkn -> npred  = this -> npred  -> data_r; 
    rkn -> mlp    = this -> mlp    -> data_r; 
   
    rkn -> particles = lamb(
        nullptr             , this -> particle_chn, nullptr,
        this -> particle_eta, this -> particle_phi, this -> particle_pt, 
        this -> particle_energy 
    ); 
    
    rkn -> nom = lamb(
            this -> tops_nom_score, this -> tops_nom_chn, this -> tops_nom_mass, 
            this -> tops_nom_eta  , this -> tops_nom_phi, this -> tops_nom_pt, 
            nullptr
    ); 

    rkn -> pr = lamb(
            this -> tops_pr_score, this -> tops_pr_chn, this -> tops_pr_mass, 
            this -> tops_pr_eta  , this -> tops_pr_phi, this -> tops_pr_pt, 
            nullptr
    ); 

    rkn -> upr = lamb(
            this -> tops_upr_score, this -> tops_upr_chn, this -> tops_upr_mass,
            this -> tops_upr_eta  , this -> tops_upr_phi, this -> tops_upr_pt, 
            nullptr
    ); 

    rkn -> truth = lamb(
            nullptr                , this -> tops_truth_chn, this -> tops_truth_mass, 
            this -> tops_truth_eta , this -> tops_truth_phi, this -> tops_truth_pt,
            nullptr
    ); 
    return rkn; 
}




linking_t::linking_t(){}
linking_t::~linking_t(){
    std::map<process_t, std::vector<rank_t*>>::iterator itp = this -> raw.begin();
    for (; itp != this -> raw.end(); ++itp){this -> vflush(&itp -> second);}
    this -> raw.clear();

}

void linking_t::getD(std::map<std::string, data_t*>* rd, long rl){
    double xl = rl;
    xl = 1.0 / xl; 

    scratch_t sch; 
    std::map<std::string, data_t*>::iterator itr = rd -> begin();
    for (; itr != rd -> end(); ++itr){
        data_t*     dt = itr -> second;
        std::string sx = itr -> first; 
        sx = this -> get_splits(&sx, "."); 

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
 
    rl = 0;  
    bool run = true;
    while (run){ 
        run *= sch.update(&sch.dint);  
        run *= sch.update(&sch.dvint);  
        run *= sch.update(&sch.dvf);  
        run *= sch.update(&sch.dvd);  

        this -> progressbar(xl * rl, this -> path);
        rank_t* rbk = sch.build(); 
        process_t pdc = process_sample(nullptr, &rbk -> dsid); 
        this -> raw[pdc].push_back(rbk); 
        rl++; 
    }
}


