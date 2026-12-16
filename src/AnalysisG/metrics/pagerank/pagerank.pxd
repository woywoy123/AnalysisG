# distutils: language=c++
# cython: language_level=3

from libcpp.string cimport string
from libcpp.vector cimport vector
from AnalysisG.core.particle_template cimport particle_template

cdef extern from "<dtypes/pagerank.h>":

    cdef cppclass pagerank_t:

        float                       score
        string*                     hashing
        vector[particle_template*]* cluster
