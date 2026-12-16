# distutils: language=c++
# cython: language_level=3

from libcpp.string cimport string
from libcpp.vector cimport vector

from AnalysisG.core.tools             cimport tools
from AnalysisG.metrics.dtypes.pairing cimport pairing_r

cdef extern from "<dtypes/prank.h>":

    cdef cppclass particle_r(tools):
        particle_r(string tpy, string mode) except+ nogil

        pairing_r[vector[double]]* pt
        pairing_r[vector[double]]* eta
        pairing_r[vector[double]]* phi
        pairing_r[vector[double]]* mass
        pairing_r[vector[double]]* energy
        pairing_r[vector[float]]*  score
        pairing_r[vector[int]]*    chn
