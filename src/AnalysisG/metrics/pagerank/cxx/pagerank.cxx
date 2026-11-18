#include <metrics/pagerank.h>


pagerank_metric::~pagerank_metric(){this -> end();}
pagerank_metric* pagerank_metric::clone(){
    return new pagerank_metric();
}

pagerank_metric::pagerank_metric(){
    this -> name = "PageRank";
}

void pagerank_metric::start(metric_t* mtx){
    this -> filename = this -> output_path + "/" + mtx -> mode() + ".root";

    std::string dcs = "accuracy_" + mtx -> mode(); 
    this -> misc      = new misc_r(dcs); 
    this -> particles = new particle_r("particle"  , dcs); 
    this -> tops_pr   = new particle_r("tops_pr"   , dcs);
    this -> tops_upr  = new particle_r("tops_upr"  , dcs); 
    this -> tops_nom  = new particle_r("tops_nom"  , dcs);
    this -> tops_tru  = new particle_r("tops_truth", dcs);

    this -> register_output(dcs, this -> misc -> dsid -> data_w); 
}

void pagerank_metric::end(){
    this -> pflush(&this -> misc); 
    this -> pflush(&this -> particles);
    this -> pflush(&this -> tops_pr);  
    this -> pflush(&this -> tops_upr);
    this -> pflush(&this -> tops_nom);
    this -> pflush(&this -> tops_tru);
}


std::vector<particle_template*> pagerank_metric::build_particles(){
    std::vector<std::vector<double>> e   = this -> get_vvd(graph_enum::data_node, "energy");
    std::vector<std::vector<double>> pt  = this -> get_vvd(graph_enum::data_node, "pt");
    std::vector<std::vector<double>> phi = this -> get_vvd(graph_enum::data_node, "phi");
    std::vector<std::vector<double>> eta = this -> get_vvd(graph_enum::data_node, "eta");
    std::vector<std::vector<int>> is_lep = this -> get_vvi(graph_enum::data_node, "is_lep");
    std::vector<std::vector<int>> is_bq  = this -> get_vvi(graph_enum::data_node, "is_b");
    std::vector<particle_template*> ptx  = this -> make_particle(&pt, &eta, &phi, &e);
    for (size_t x(0); x < ptx.size(); ++x){
        if (is_lep[x][0] > 0){ptx[x] -> pdgid = 11;}
        if ( is_bq[x][0] > 0){ptx[x] -> pdgid = 5;}
    }
    return ptx;
}

std::vector<particle_template*> pagerank_metric::build_top(
        std::map<int, std::map<int, particle_template*>>* mx
){
    std::vector<particle_template*> out = {}; 
    std::map<double, particle_template*> tops_ = {}; 
    std::map<int, std::map<int, particle_template*>>::iterator itr = mx -> begin(); 
    for (; itr != mx -> end(); ++itr){
        std::vector<particle_template*> tmp; 
        std::map<int, particle_template*>::iterator itx = itr -> second.begin(); 
        for (; itx != itr -> second.end(); ++itx){tmp.push_back(itx -> second);}
        particle_template* px = nullptr; 
        this -> sum(&tmp, &px); 
        double mass = px -> mass; 
        if (tops_.count(mass)){continue;}
        tops_[mass] = px;
        out.push_back(px); 
    }
    return out; 
}





