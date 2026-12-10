#pragma once
#include "astro.hpp"

namespace astro {
struct RotationEstimate {
    double rate = 0, total = 0, duration = 0, correlation = 0;
    bool usable = false;
    QString reason;
};
double altAzRate(double latitude, double altitude, double azimuth);
RotationEstimate estimateRotation(const Sequence &, const Alignment &, const Settings &,
                                  const Progress & = {});
struct KernelAdvice {
    double width = 0, cv = 0, minRelative = 0;
    QString reason;
};
struct KeepAdvice {
    int percent = 100, frames = 0;
    double width = 0;
    QString reason;
};
KernelAdvice recommendKernel(const Sequence &, const Alignment &, const Settings &, const Progress & = {});
KeepAdvice recommendKeep(const Sequence &, const Alignment &, const Settings &, const Progress & = {});
std::vector<WeightStats> weightStats(const Image &);
void measurePsf(Image &, const Settings &);
} // namespace astro
