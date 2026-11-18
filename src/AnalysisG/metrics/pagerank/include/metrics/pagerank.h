#ifndef METRIC_PAGERANK_H
#define METRIC_PAGERANK_H

#include <templates/particle_template.h>
#include <templates/metric_template.h>

#include <metrics/fetching.h>
#include <dtypes/particle.h>

class pagerank_metric: public metric_template 
{
    public:
        pagerank_metric();
        ~pagerank_metric()                   override; 
        pagerank_metric* clone()             override; 
        void start(metric_t* mtx)            override; 
        void define_metric(metric_t* mtx)    override; 
        void define_variables(metric_t* mtx) override; 
        void end()                           override;

        std::vector<particle_template*> build_particles(); 
        std::vector<particle_template*> build_top(
            std::map<int, std::map<int, particle_template*>>* mx
        ); 
 
        double          alpha = 0.85; 
        double       norm_lim = 1e-6; 
        unsigned long max_itr = 1e6; 

    private: 

        misc_r*     misc      = nullptr; 
        particle_r* particles = nullptr; 
        particle_r* tops_pr   = nullptr;
        particle_r* tops_upr  = nullptr; 
        particle_r* tops_nom  = nullptr;
        particle_r* tops_tru  = nullptr;
}; 






#endif
