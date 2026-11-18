# distuils: language=c++
# cython: language_level=3


from AnalysisG.core.metric_template cimport *
from AnalysisG.core.io              cimport io

from libcpp          cimport bool
from libcpp.map      cimport map
from libcpp.string   cimport string
from libcpp.vector   cimport vector

cdef extern from "<metrics/pagerank.h>":

    cdef cppclass linking_t:
        linking_t()                                  except+ nogil
        void getD(map[string, data_t*]* rd, long rl) except+ nogil
        string path

    cdef cppclass info_k:
        long index
        string mrk
        string epoch
        string kfold

        bool is_file

        linking_t* train
        linking_t* valid
        linking_t* eval

    cdef cppclass group_k:
        map[string, long] index
        vector[info_k]    dset

    cdef cppclass setup_t:
        int epoch
        int kfolds
        int threads
        string output
        group_k grps

    cdef cppclass pagerank_metric(metric_template):
        pagerank_metric() except + nogil

    cdef cppclass fetching(tools):
        fetching() except+ nogil

        void set_figures(vector[string]* ipt)          except+ nogil
        void set_modes(  vector[string]* ipt)          except+ nogil
        void set_model(string mrk, vector[string] ipt) except+ nogil
        void reference(info_k* lnk)                    except+ nogil
        void organize()                                except+ nogil

        setup_t params


cdef class PageRankMetric(MetricTemplate):

    cdef pagerank_metric* mtp
    cdef fetching*        fth
    cdef setup_t*      params

    cdef public default_plt

    cdef public dict targets
    cdef public dict plots

    cdef public str  output
    cdef public str  cache
    cdef public str  weights

    cdef public int  threads

cdef inline void fetch_data(
    linking_t* lk, vector[string] trdata, vector[string] lfdata
) except+ nogil:
    if lk is NULL: return
    cdef io* rdx = new io();

    rdx.shush  = True
    rdx.trees  = trdata
    rdx.leaves = lfdata

    rdx.root_files[lk.path] = False
    rdx.check_root_file_paths()
    rdx.root_begin()

    cdef long rl = 0
    cdef pair[string, long] itx
    for itx in rdx.root_size():
        if rl > itx.second: continue
        rl = itx.second
    lk.getD(rdx.get_data(), rl)

    rdx.root_end()
    del rdx; rdx = NULL


