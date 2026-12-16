# distutils: language=c++
# cython: language_level=3

from libcpp.string cimport string
from libcpp.vector cimport vector

from AnalysisG.core.tools             cimport tools
from AnalysisG.metrics.dtypes.pairing cimport pairing_r

cdef extern from "<dtypes/misc.h>":

    cdef cppclass misc_r(tools):
        misc_r(string mode) except+ nogil

        pairing_r[int]*           dsid
        pairing_r[int]*           ntops_prd
        pairing_r[int]*           ntops_tru
        pairing_r[int]*           process_idx
        pairing_r[float]*         average_edge
        pairing_r[vector[float]]* ntops_scores
