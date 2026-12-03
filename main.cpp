#include <cmath>
#include <cstdio>
#include <Eigen/Dense>

const double PI = 3.14159265358979323846;

struct Vec3 { double x, y, z; };// для хранения числа
struct RV   { Vec3 r, v; };
struct Kep  { double a, e, i, raan, w, nu; };

Vec3   sub  (Vec3 A, Vec3 B) { return {A.x - B.x, A.y - B.y, A.z - B.z}; }
Vec3   cross(Vec3 A, Vec3 B) { return {A.y*B.z - A.z*B.y, A.z*B.x - A.x*B.z, A.x*B.y - A.y*B.x}; }
double dot  (Vec3 A, Vec3 B) { return A.x*B.x + A.y*B.y + A.z*B.z; }
double norm (Vec3 A)         { return std::sqrt(dot(A, A)); }

Kep RVtoKep(RV s, double mu) {
    Vec3 r = s.r, v = s.v;
    double rN = norm(r), v2 = dot(v, v);

    Vec3 h = cross(r, v);
    double hN = norm(h);
    Vec3 hHat = {h.x/hN, h.y/hN, h.z/hN};

    Vec3 N = {-h.y, h.x, 0};
    double NN = norm(N);
    Vec3 e1 = NN > 1e-15 ? Vec3{N.x/NN, N.y/NN, N.z/NN} : Vec3{1, 0, 0};
    Vec3 e2 = cross(hHat, e1);

    double f = v2 - mu/rN;
    double rv = dot(r, v);
    Vec3 evec = {(f*r.x - rv*v.x)/mu, (f*r.y - rv*v.y)/mu, (f*r.z - rv*v.z)/mu};
    double e = norm(evec);

    double a = -mu / (2.0 * (v2/2 - mu/rN));
    double i = std::atan2(std::sqrt(h.x*h.x + h.y*h.y), h.z);
    double raan = std::atan2(e1.y, e1.x);

    Vec3 g1 = e > 1e-15 ? Vec3{evec.x/e, evec.y/e, evec.z/e} : e1;
    Vec3 g2 = cross(hHat, g1);
    double w  = std::atan2(dot(g1, e2), dot(g1, e1));
    double nu = std::atan2(dot(r, g2), dot(r, g1));

    return {a, e, i, raan, w, nu};
}

RV KepToRV(Kep k, double mu) {
    double p = k.a * (1 - k.e*k.e);
    double r = p / (1 + k.e * std::cos(k.nu));

    double cU = std::cos(k.w + k.nu), sU = std::sin(k.w + k.nu);
    double cI = std::cos(k.i),         sI = std::sin(k.i);
    double cR = std::cos(k.raan),      sR = std::sin(k.raan);
    double cN = std::cos(k.nu),        sN = std::sin(k.nu);
    double cW = std::cos(k.w),         sW = std::sin(k.w);

    Vec3 pos = {
        r * (cU*cR - cI*sU*sR),
        r * (cU*sR + cI*sU*cR),
        r * (sU*sI)
    };

    double V = std::sqrt(mu/p), d = cN + k.e;
    Vec3 vel = {
        V * (d*(-sW*cR - cI*sR*cW) - sN*(cW*cR - cI*sR*sW)),
        V * (d*(-sW*sR + cI*cR*cW) - sN*(cW*sR + cI*cR*sW)),
        V * (d* sI*cW             - sN* sI*sW)
    };

    return {pos, vel};
}

int main() {
    double mu = 3.986004418e14;

    RV s0 = {{7000e3, 1000e3, 500e3}, {-1000, 7500, 1000}};

    Kep el = RVtoKep(s0, mu);
    RV  s1 = KepToRV(el, mu);

    printf("a = %.3f km, e = %.6f, i = %.3f deg\n",
           el.a/1e3, el.e, el.i*180/PI);

    printf("|r - r'| = %.3e m\n",   norm(sub(s1.r, s0.r)));
    printf("|v - v'| = %.3e m/s\n", norm(sub(s1.v, s0.v)));
    return 0;
}
