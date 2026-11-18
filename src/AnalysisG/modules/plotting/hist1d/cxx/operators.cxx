#include <visual/TH1F.h>

th1f& th1f::operator += (const th1f& other){
    return *this;
}

th1f th1f::operator+(const th1f& other){
    return *this + other;
}
