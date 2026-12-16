# distutils: language=c++
# cython: language_level=3

from AnalysisG.metrics.dtypes.rank cimport rank_t

cdef extern from "<dtypes/scratch.h>":

    cdef cppclass scratch_t:
        scratch_t() except+ nogil
        rank_t* build() except+ nogil
