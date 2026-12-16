# distutils: language=c++
# cython: language_level=3

from AnalysisG.metrics.dtypes.enums cimport *
from AnalysisG.metrics.dtypes.rank  cimport rank_t
from AnalysisG.core.roc             cimport mode_enum
from libcpp.string cimport string
from libcpp.vector cimport vector
from libcpp.map    cimport map
from libcpp        cimport bool

cdef extern from "<dtypes/params.h>":

    cdef cppclass fmeta_t:

        fmeta_t()    except+ nogil
        void clear() except+ nogil

        vector[rank_t*]* raw_train
        vector[rank_t*]* raw_valid
        vector[rank_t*]* raw_eval

        vector[rank_t*]* adj_train
        vector[rank_t*]* adj_valid
        vector[rank_t*]* adj_eval

        long index
        long epoch
        long kfold

        string* mrk
        string* pth

    cdef cppclass parameters_t:

        map[mode_enum, bool] modes
        map[figures_e, bool] figures

        vector[string] paths
        vector[string] models
        long epochs

        string source
        string output
        long threads


