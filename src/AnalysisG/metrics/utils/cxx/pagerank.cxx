#include <utils/pagerank.h>

std::map<std::string, pagerank_t>* pagerank(
        std::map<int, std::map<std::string, particle_template*>>* cluster, 
        std::map<int, std::map<int, float>>* bin_data, 
        float alpha, long max_iter, float norm_lim, int nprt
){
    int e = cluster -> size(); 
    float n_nodes = 1.0 / float(e); 
    std::map<int, std::map<int, float>> Mij; 
    std::map<int, std::map<std::string, particle_template*>>::iterator itr;

    for (itr = cluster -> begin(); itr != cluster -> end(); ++itr){
        int src = itr -> first; 
        for (int y(0); y < e; ++y){Mij[src][y] = (src != y) * (*bin_data)[src][y];}
    }

    std::map<int, float> pr_;
    for (int y(0); y < e; ++y){
        float sm = 0; 
        for (int x(0); x < e; ++x){sm += Mij[x][y];} 

        sm = (sm) ? 1.0/sm : 0; 
        for (int x(0); x < e; ++x){Mij[x][y] = ( (sm) ? Mij[x][y] * sm : n_nodes ) * alpha;}
        pr_[y] = Mij[y][y]; //(*bin_data)[y][y] * n_nodes;  
    }

    std::map<int, float> PR = pr_; 
    for (long t(0); t < max_iter; ++t){
        pr_.clear(); 
        float sx = 0; 
        for (int y(0); y < e; ++y){
            for (int x(0); x < e; ++x){pr_[y] += (Mij[y][x] * PR[x]);}
            pr_[y] += (1 - alpha) * n_nodes; 
            sx += pr_[y]; 
        }
         
        sx = 1.0 / sx; 
        float norm = 0; 
        for (itr = cluster -> begin(); itr != cluster -> end(); ++itr){
            int src = itr -> first; 
            pr_[src] = pr_[src] * sx;
            norm += std::abs(pr_[src] - PR[src]); 
            PR[src] = pr_[src]; 
        }
        if (norm > norm_lim){continue;}

        norm = 0; 
        for (int x(0); x < e; ++x){
            float sc = 0; 
            for (int y(0); y < e; ++y){sc += (x != y) * Mij[x][y] * (pr_[y]);}
            PR[x] = sc; norm += sc;
        }
        if (!norm){break;}
        for (int x(0); x < e; ++x){PR[x] = PR[x] / norm;}
        break; 
    }

    for (itr = cluster -> begin(); itr != cluster -> end(); ++itr){
        int src = itr -> first; 
        if (!PR[src]){continue;}

        std::map<std::string, particle_template*> tmp; 
        std::map<std::string, particle_template*>::iterator itp;

        for (itp = itr -> second.begin(); itp != itr -> second.end(); ++itp){
            particle_template* ptr = itp -> second; 

            if ((*bin_data)[src][ptr -> index] < 0.5){continue;}
            tmp[ptr -> hash] = ptr;

            std::map<std::string, particle_template*> mps = (*cluster)[ptr -> index]; 
            std::map<std::string, particle_template*>::iterator itx = mps.begin(); 
            for (; itx != mps.end(); ++itx){
                ptr = itx -> second; 
                if (tmp.count(ptr -> hash) || cluster -> count(ptr -> index)){continue;}

                tmp[ptr -> hash] = itx -> second;
                mps = (*cluster)[ptr -> index]; 

                itx = mps.begin(); 
                if (mps.size()){continue;}
                break; 
            }
        }
        if (int(tmp.size()) <= nprt){continue;}

        //std::string hash = ""; 
        //for (itp = tmp.begin(); itp != tmp.end(); ++itp){hash = tools::hash(hash + itp -> first);}
        //if (out -> count(hash)){continue;}

        //for (itp = tmp.begin(); itp != tmp.end(); ++itp){(*bin_out)[hash] += PR[itp -> second -> index];}
        //(*out)[hash] = this -> vectorize(&tmp); 
    }
    return nullptr;
}




