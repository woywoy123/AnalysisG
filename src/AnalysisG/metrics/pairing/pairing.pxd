# distutils: language=c++
# cython: language_level=3

from libcpp        cimport bool
from libcpp.map    cimport map
from libcpp.string cimport string
from libcpp.vector cimport vector

from AnalysisG.core.structs        cimport data_t
from AnalysisG.core.tools          cimport tools
from AnalysisG.metrics.dtypes.rank cimport rank_t

cdef extern from "<dtypes/pairing.h>":

    cdef cppclass pairing_r[T](tools):
        pairing_r(string nm, string mode) except+ nogil
        pairing_r(string nm, data_t* dt)  except+ nogil
        bool fetch() except+ nogil

        data_t* dtr
        string  name
        T       data_r

    vector[rank_t*]* getData(map[string, data_t*]* rd, long* rl) except+ nogil
