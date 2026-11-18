#ifndef PAGERANK_METRIC_FETCHING
#define PAGERANK_METRIC_FETCHING

#include <notification/notification.h>
#include <dtypes/types.h>
#include <tools/tools.h>


class fetching : 
    public tools,
    public notification
{

    public:
        fetching(); 
        ~fetching(); 

        void set_figures(std::vector<std::string>* ipt); 
        void set_modes(  std::vector<std::string>* ipt); 
        void set_model(std::string mrk, std::vector<std::string> ipt); 
        void organize(); 

        void reference(info_k* lnk); 

        setup_t params;

    private:
        





}; 


#endif
