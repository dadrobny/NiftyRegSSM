// OpenCL is not supported for this test
#undef USE_OPENCL

#include "_reg_f3d_ssm.h"
#include "F3dContent.h"
#include "reg_test_common.h"
#include <array>
#include <catch2/matchers/catch_matchers_string.hpp>

/*
    The registration constrained to a shape model, on images whose transformation is known.

    The floating image samples an analytic intensity, moved by a pose. The reference image samples the same
    intensity through the model at known weights. Pose and weights therefore align the images exactly, apart from
    the linear interpolation of the floating image.

      - GRADIENT: the gradient of the weights is compared to central differences of the objective function. The
        bending and linear energies are smooth functions of the grid with exact gradients. The gradient of the
        SSD is approximate, as it interpolates the gradient of the floating image, so it has to be within 10%.
        The NMI of such small images is too irregular for finite differences; the recovery relies on it.
      - STEP: a unit step moves the furthest control point by 1 mm, which the stopping criterion relies on.
      - RECOVERY: the known weights are found from zero weights, over two levels, and the output grid is the one
        that the posed model generates from the output weights.
      - FREE GRID: at the last level, the control points follow a transformation that the model can't generate, and
        a larger weight of the penalty brings them closer to the model.
      - VALIDATION: what would leave the model, or read outside its grid, is refused.

    The mask leaves out the border, where voxels enter and leave the floating image.
*/

using Catch::Matchers::ContainsSubstring;

namespace {

const vector<float> kWeights{1.2f, -0.8f};

struct Problem {
    std::string name;
    NiftiImage reference;
    NiftiImage floating;
    NiftiImage mask;
    NiftiImage modelImage;
    mat44 pose;
};

double Intensity(const float *point) {
    return 100 + 40 * cos(0.21 * point[0] + 0.4) * cos(0.17 * point[1] + 1.1) * cos(0.19 * point[2] + 0.7) +
           25 * cos(0.11 * point[0] - 0.07 * point[1] + 0.13 * point[2] + 2);
}

// Set every voxel from its index along each axis
template<class Function>
void Fill(NiftiImage& image, Function&& function) {
    auto ptr = image.data();
    size_t i = 0;
    for (int z = 0; z < image->nz; ++z)
        for (int y = 0; y < image->ny; ++y)
            for (int x = 0; x < image->nx; ++x, ++i)
                ptr[i] = function(x, y, z);
}

// Two smooth displacement fields with components of up to 2.5 and 1.5 mm
NiftiImage MakeModelImage(const NiftiImage& identityGrid) {
    vector<NiftiImage> grids;
    const size_t nodeNumber = identityGrid.nVoxelsPerVolume();
    for (const auto& [score1, score2]: {std::pair{1., 1.}, {-1., 1.}, {1., -1.}, {-1., -1.}}) {
        NiftiImage grid(identityGrid);
        float *gridPtr = static_cast<float *>(grid->data);
        size_t i = 0;
        for (int z = 0; z < grid->nz; ++z)
            for (int y = 0; y < grid->ny; ++y)
                for (int x = 0; x < grid->nx; ++x, ++i)
                    for (int d = 0; d < grid->nu; ++d)
                        gridPtr[d * nodeNumber + i] +=
                            static_cast<float>(score1 * 2.5 * cos(0.35 * x + 0.8 * d) * cos(0.3 * y + 0.2 * z) +
                                               score2 * 1.5 * sin(0.45 * y - 0.9 * d + 0.3 * x - 0.35 * z));
        grids.push_back(std::move(grid));
    }
    const ShapeModel model(grids, ShapeModel::Pose::None);
    REQUIRE(model.GetModeNumber() == kWeights.size());
    return model.GetImage();
}

// The deviation, in mm, moves the control points of the known transformation away from the model
Problem MakeProblem(const bool is3d, const bool anisotropic, const float deviation = 0) {
    // The pyramid only downsamples the axes of the 2D image, which keeps the 3D one small
    using Dims = vector<NiftiImage::dim_t>;
    NiftiImage reference(is3d ? Dims{36, 36, 36} : Dims{64, 64}, NIFTI_TYPE_FLOAT32);
    if (anisotropic)
        setAnisotropicSform(reference);
    else
        setIdentitySform(reference);
    // The pyramid is resampled through the qform
    reference->qform_code = 1;
    reference->qto_xyz = reference->sto_xyz;
    reference->qto_ijk = reference->sto_ijk;
    nifti_mat44_to_quatern(reference->qto_xyz, &reference->quatern_b, &reference->quatern_c, &reference->quatern_d,
                           &reference->qoffset_x, &reference->qoffset_y, &reference->qoffset_z, nullptr, nullptr,
                           nullptr, &reference->qfac);

    NiftiImage grid = CreateControlPointGrid(reference, kProductionGridSpacing);
    const NiftiImage modelImage = MakeModelImage(grid);
    ShapeModel(modelImage).UpdateGrid(kWeights, grid);
    float *gridPtr = static_cast<float *>(grid->data);
    for (size_t i = 0; i < grid.nVoxels(); ++i)
        gridPtr[i] += deviation * sinf(1.1f * i);
    NiftiImage field = CreateDeformationField(reference);
    reg_spline_getDeformationField(grid, field, nullptr, false, true);
    const float *fieldPtr = static_cast<float *>(field->data);
    const size_t voxelNumber = reference.nVoxels();
    Fill(reference, [&, i = size_t(0)](int, int, int) mutable {
        float point[3]{};
        for (int d = 0; d < field->nu; ++d)
            point[d] = fieldPtr[d * voxelNumber + i];
        ++i;
        return Intensity(point);
    });

    const mat44 pose = makeRotationScalingAffine(is3d, 0.05f, {1.5f, -1.f, 0.8f});
    NiftiImage floating(reference);
    const mat44 voxelToIntensity = nifti_mat44_inverse(pose) * floating->sto_xyz;
    Fill(floating, [&](int x, int y, int z) {
        const float voxel[3]{static_cast<float>(x), static_cast<float>(y), static_cast<float>(z)};
        float point[3];
        Mat44Mul(voxelToIntensity, voxel, point);
        return Intensity(point);
    });

    NiftiImage mask(reference);
    Fill(mask, [&](int x, int y, int z) {
        const auto isInside = [](const int i, const int size) { return i >= 6 && i < size - 6; };
        return isInside(x, mask->nx) && isInside(y, mask->ny) && (!is3d || isInside(z, mask->nz)) ? 1 : 0;
    });
    return {(is3d ? "3D"s : "2D"s) + (anisotropic ? " anisotropic" : " identity"),
            std::move(reference),
            std::move(floating),
            std::move(mask),
            modelImage,
            pose};
}

vector<Problem> MakeProblems() {
    vector<Problem> problems;
    for (const bool is3d: {false, true})
        for (const bool anisotropic: {false, true})
            problems.push_back(MakeProblem(is3d, anisotropic));
    return problems;
}

class Registration: public reg_f3d_ssm {
  public:
    explicit Registration(const Problem& problem, const PlatformType platformType = PlatformType::Cpu):
        reg_f3d_ssm(1, 1, ShapeModel(problem.modelImage)) {
        SetReferenceImage(problem.reference);
        SetFloatingImage(problem.floating);
        SetReferenceMask(problem.mask);
        SetAffineTransformation(problem.pose);
        SetPlatformType(platformType);
        DoNotPrintOutInformation();
        SetLevelNumber(2);
    }

    /// Return the weights of the similarity, bending energy, linear energy and shape model
    std::array<float, 4> GetNormalisedWeights() {
        CheckParameters();
        return {similarityWeight, bendingEnergyWeight, linearEnergyWeight, modelWeight};
    }
    double GetWeightedPenalty() const { return currentWSsm; }
    float *GetGridGradient() {
        return static_cast<float *>(dynamic_cast<F3dContent&>(*con).GetTransformationGradient()->data);
    }
    // Move the control points along a fixed direction
    void MoveGrid(const float scale) {
        F3dContent& content = dynamic_cast<F3dContent&>(*con);
        NiftiImage& grid = content.GetControlPointGrid();
        float *gridPtr = static_cast<float *>(grid->data);
        for (size_t i = 0; i < grid.nVoxels(); ++i)
            gridPtr[i] += scale * cosf(0.7f * i);
        content.UpdateControlPointGrid();
    }
    void StartFinestLevel() {
        Initialise();
        InitCurrentLevel(1);
        InitialiseSimilarity();
        SetOptimiser();
    }
    double GetValue(const vector<float>& weights) {
        modeWeights = weights;
        return GetObjectiveFunctionValue();
    }
    vector<float> GetGradient(const vector<float>& weights) {
        modeWeights = weights;
        GetObjectiveFunctionGradient();
        return modeWeightGradient;
    }
    vector<float> GetNormalisedGradient(const vector<float>& weights) {
        GetGradient(weights);
        NormaliseGradient();
        return modeWeightGradient;
    }
};

// The gradient is the opposite of the derivative of the objective function, as for the control points
void RequireGradient(Registration& reg, const double tolerance) {
    const vector<float> weights{0.3f, 0.2f};
    const float step = 0.05f;
    const vector<float> gradient = reg.GetGradient(weights);
    for (size_t k = 0; k < weights.size(); ++k) {
        vector<float> plus(weights), minus(weights);
        plus[k] += step;
        minus[k] -= step;
        const double expected = (reg.GetValue(minus) - reg.GetValue(plus)) / (2 * step);
        INFO("mode " << k << ": " << gradient[k] << " instead of " << expected);
        REQUIRE(std::abs(expected) > 1e-4);
        REQUIRE(std::abs(gradient[k] - expected) < tolerance * std::abs(expected));
    }
}

} // namespace

TEST_CASE("Shape model registration computes the gradient of the weights", "[unit]") {
    for (const Problem& problem: MakeProblems()) {
        for (const auto& platformType: PlatformTypes) {
            const std::string name = problem.name + " platform " + std::to_string(int(platformType));
            DYNAMIC_SECTION(name << " penalty terms") {
                Registration reg(problem, platformType);
                reg.SetBendingEnergyWeight(0.3f);
                reg.SetLinearEnergyWeight(0.7f);
                reg.StartFinestLevel();
                RequireGradient(reg, 0.01);
            }
            DYNAMIC_SECTION(name << " model penalty") {
                Registration reg(problem, platformType);
                reg.SetShapeModelWeight(1);
                reg.StartFinestLevel();
                RequireGradient(reg, 0.01);
                // The mean of the squared weights
                reg.GetValue({3.f, -1.f});
                REQUIRE(std::abs(reg.GetWeightedPenalty() / 5 - 1 / 1.011) < 1e-4);
            }
            DYNAMIC_SECTION(name << " SSD") {
                Registration reg(problem, platformType);
                reg.UseSSD(0, true);
                reg.StartFinestLevel();
                RequireGradient(reg, 0.1);
            }
            DYNAMIC_SECTION(name << " SSD, approximated gradient") {
                Registration reg(problem, platformType);
                reg.UseSSD(0, true);
                reg.UseApproximatedGradient();
                reg.StartFinestLevel();
                RequireGradient(reg, 0.05);
            }
        }
    }
}

TEST_CASE("Shape model registration takes steps in millimetres", "[unit]") {
    for (const Problem& problem: MakeProblems()) {
        DYNAMIC_SECTION(problem.name) {
            Registration reg(problem);
            reg.StartFinestLevel();
            const vector<float> step = reg.GetNormalisedGradient({0.3f, 0.2f});

            ShapeModel model(problem.modelImage);
            model.ApplyPose(problem.pose);
            const NiftiImage mean = model.CreateGrid();
            NiftiImage moved(mean);
            model.UpdateGrid(step, moved);
            const auto meanPtr = mean.data();
            const auto movedPtr = moved.data();
            const size_t nodeNumber = mean.nVoxelsPerVolume();
            double maxLength = 0;
            for (size_t i = 0; i < nodeNumber; ++i) {
                double squaredLength = 0;
                for (int d = 0; d < mean->nu; ++d) {
                    const size_t index = d * nodeNumber + i;
                    squaredLength += Square(static_cast<double>(movedPtr[index]) - static_cast<double>(meanPtr[index]));
                }
                maxLength = std::max(maxLength, sqrt(squaredLength));
            }
            REQUIRE(std::abs(maxLength - 1) < 1e-3);
        }
    }
}

TEST_CASE("Shape model registration recovers known weights", "[unit]") {
    for (const Problem& problem: MakeProblems()) {
        for (const auto& platformType: PlatformTypes) {
            for (const bool useConjugateGradient: {true, false}) {
                DYNAMIC_SECTION(problem.name << " platform " << int(platformType)
                                             << (useConjugateGradient ? " conjugate gradient" : " gradient ascent")) {
                    Registration reg(problem, platformType);
                    // The penalty terms would move the optimum away from the known weights
                    reg.SetBendingEnergyWeight(0);
                    reg.SetLinearEnergyWeight(0);
                    // The default NMI is slow to optimise in 3D in a Debug build, so it is only used once there
                    if (problem.reference->nz > 1 && !useConjugateGradient)
                        reg.UseSSD(0, true);
                    if (!useConjugateGradient)
                        reg.DoNotUseConjugateGradient();
                    reg.Run();

                    const vector<float>& weights = reg.GetModeWeights();
                    for (size_t k = 0; k < kWeights.size(); ++k) {
                        INFO("mode " << k << ": " << weights[k] << " instead of " << kWeights[k]);
                        // About 0.1 mm for the largest mode: the interpolation shifts the optimum slightly
                        REQUIRE(std::abs(weights[k] - kWeights[k]) < 0.05f);
                    }

                    ShapeModel model(problem.modelImage);
                    model.ApplyPose(problem.pose);
                    NiftiImage expected = model.CreateGrid();
                    model.UpdateGrid(weights, expected);
                    REQUIRE(CompareImages(reg.GetControlPointPositionImage(), expected).max == 0);
                }
            }
        }
    }
}

TEST_CASE("Shape model registration computes the gradient of a free grid", "[unit]") {
    for (const Problem& problem: MakeProblems()) {
        for (const auto& platformType: PlatformTypes) {
            DYNAMIC_SECTION(problem.name << " platform " << int(platformType)) {
                Registration reg(problem, platformType);
                reg.SetBendingEnergyWeight(0.3f);
                reg.SetLinearEnergyWeight(0.3f);
                reg.SetShapeModelWeight(0.6f);
                reg.FreeLastLevel(0.5f);
                reg.StartFinestLevel();
                // Away from the model, where the penalty has a gradient
                reg.MoveGrid(0.4f);
                reg.GetValue({0.f, 0.f});
                REQUIRE(reg.GetWeightedPenalty() > 0);
                reg.GetGradient({0.f, 0.f});
                const float *gradient = reg.GetGridGradient();
                double projected = 0;
                for (size_t i = 0; i < ShapeModel(problem.modelImage).CreateGrid().nVoxels(); ++i)
                    projected += gradient[i] * cosf(0.7f * i);
                const float step = 0.1f;
                reg.MoveGrid(step);
                const double plus = reg.GetValue({0.f, 0.f});
                reg.MoveGrid(-2 * step);
                const double minus = reg.GetValue({0.f, 0.f});
                const double expected = (minus - plus) / (2 * step);
                INFO(projected << " instead of " << expected);
                REQUIRE(std::abs(projected - expected) < 0.01 * std::abs(expected));
            }
        }
    }
}

TEST_CASE("Shape model registration follows a transformation outside the model with a free grid", "[unit]") {
    for (const bool is3d: {false, true}) {
        const Problem problem = MakeProblem(is3d, false, 1.5f);
        for (const auto& platformType: PlatformTypes) {
            DYNAMIC_SECTION(problem.name << " platform " << int(platformType)) {
                const auto run = [&](const float weight, const bool isGridFree) {
                    Registration reg(problem, platformType);
                    reg.UseSSD(0, true);
                    reg.SetShapeModelWeight(weight);
                    reg.SetMaximalIterationNumber(30);
                    if (isGridFree)
                        reg.FreeLastLevel(0.5f);
                    reg.Run();
                    const NiftiImage warped = reg.GetWarpedImage()[0];
                    const auto warpedPtr = warped.data();
                    const auto referencePtr = problem.reference.data();
                    const auto maskPtr = problem.mask.data();
                    double difference = 0;
                    size_t voxelNumber = 0;
                    for (size_t i = 0; i < warped.nVoxels(); ++i) {
                        // The warped image is NaN outside the floating image
                        const double value = warpedPtr[i];
                        if (value != value || static_cast<float>(maskPtr[i]) == 0)
                            continue;
                        difference += Square(value - static_cast<double>(referencePtr[i]));
                        ++voxelNumber;
                    }
                    difference /= voxelNumber;

                    ShapeModel model(problem.modelImage);
                    model.ApplyPose(problem.pose);
                    model.SetTolerance(1);
                    NiftiImage grid = reg.GetControlPointPositionImage(), closest(grid);
                    const vector<float> weights = model.EstimateWeights(grid);
                    model.UpdateGrid(weights, closest);
                    reg_tools_subtractImageFromImage(grid, closest, closest);
                    const auto residualPtr = closest.data();
                    double distance = 0;
                    for (size_t i = 0; i < closest.nVoxels(); ++i)
                        distance += Square(static_cast<double>(residualPtr[i]));
                    return std::pair{difference, distance};
                };
                const auto constrained = run(0, false);
                double difference = 0, distance = std::numeric_limits<double>::max();
                for (const float weight: {1e-5f, 1e-3f}) {
                    const auto free = run(weight, true);
                    INFO("weight " << weight << ": difference " << free.first << " after " << difference << " and "
                                   << constrained.first << " constrained, distance " << free.second);
                    REQUIRE(free.first < constrained.first);
                    REQUIRE(free.first > difference);
                    REQUIRE(free.second < distance);
                    std::tie(difference, distance) = free;
                }
            }
        }
    }
}

TEST_CASE("Shape model registration refuses what does not fit the model", "[validation]") {
    const Problem problem = MakeProblem(true, false);
    Registration reg(problem);
    const auto requireRejected = [&](const std::string& diagnosis) {
        REQUIRE_THROWS_WITH(reg.Run(), ContainsSubstring(diagnosis));
    };

    SECTION("Input control point grid") {
        reg.SetControlPointGridImage(ShapeModel(problem.modelImage).CreateGrid());
        requireRejected("input control point grid");
    }
    SECTION("Weight") {
        for (const float weight:
             {-1.f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()})
            REQUIRE_THROWS_WITH(reg.SetShapeModelWeight(weight), ContainsSubstring("finite and not negative"));
    }
    SECTION("Tolerance") { REQUIRE_THROWS_WITH(reg.FreeLastLevel(0), ContainsSubstring("has to be positive")); }
    SECTION("Jacobian penalty term") {
        reg.SetJacobianLogWeight(0.1f);
        requireRejected("Jacobian penalty term");
    }
    SECTION("Optimisation along some axes") {
        reg.NoOptimisationAlongY();
        requireRejected("restricted to some axes");
    }
    SECTION("Images of the other dimensionality") {
        const Problem problem2d = MakeProblem(false, false);
        reg.SetReferenceImage(problem2d.reference);
        reg.SetFloatingImage(problem2d.floating);
        reg.SetReferenceMask(problem2d.mask);
        requireRejected("shape model");
    }
    SECTION("Reference image in another space") {
        NiftiImage reference(problem.reference);
        SECTION("Origin") { reference->sto_xyz.m[1][3] += 1; }
        SECTION("Orientation") { reference->sto_xyz.m[0][1] = 0.1f; }
        reg.SetReferenceImage(reference);
        requireRejected("does not match the space of the reference image");
    }
    SECTION("Reference image larger than the grid, but not at the only level performed") {
        // The last voxel is the 66th at full resolution and the 65th at half resolution; the grid covers 65 voxels
        const Problem problem2d = MakeProblem(false, false);
        NiftiImage reference({66, 64}, NIFTI_TYPE_FLOAT32);
        setIdentitySform(reference);
        Registration reg2d(problem2d);
        reg2d.SetReferenceImage(reference);
        reg2d.SetReferenceMask({});
        reg2d.SetLevelToPerform(1);
        REQUIRE_THROWS_WITH(reg2d.Run(), ContainsSubstring("does not match the space of the reference image"));
    }
    SECTION("Reference image larger than the grid") {
        NiftiImage reference({36, 36, 48}, NIFTI_TYPE_FLOAT32);
        setIdentitySform(reference);
        reg.SetReferenceImage(reference);
        reg.SetReferenceMask({});
        requireRejected("does not match the space of the reference image");
    }
}

TEST_CASE("Shape model registration normalises the weights of all the terms together", "[unit]") {
    const Problem problem = MakeProblem(false, false);
    const auto requireWeights = [&](const float weight, const std::array<float, 4>& expected) {
        Registration reg(problem);
        reg.SetBendingEnergyWeight(weight);
        reg.SetLinearEnergyWeight(weight);
        reg.SetShapeModelWeight(weight);
        const std::array<float, 4> weights = reg.GetNormalisedWeights();
        for (size_t i = 0; i < weights.size(); ++i)
            REQUIRE(std::abs(weights[i] - expected[i]) < 1e-6f);
    };
    requireWeights(0.1f, {0.7f, 0.1f, 0.1f, 0.1f});
    // The penalties keep their ratios, also when they already add up to more than 1 without the shape model
    requireWeights(1, {0, 1 / 3.f, 1 / 3.f, 1 / 3.f});
}
