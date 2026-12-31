// OpenCL is not supported for this test
#undef USE_OPENCL

#include "_reg_ReadWriteImage.h"
#include "reg_test_common.h"
#include "ShapeModel.h"
#include <catch2/matchers/catch_matchers_string.hpp>
#include <chrono>
#include <filesystem>

/*
    The shape model, checked against properties that do not depend on how it is computed.

      - RECOVERY: grids are generated as mean + sum_k score_k * sd_k * u_k, with orthonormal fields u_k
        and zero-mean, unit-variance, uncorrelated scores. The principal components are then known
        exactly: the modes are +-sd_k * u_k, in decreasing order of sd_k.
      - REPRODUCTION: N grids span at most N - 1 modes, so the mean and all the modes generate every
        training grid.
      - EQUIVARIANCE: moving each training grid by its own transformation leaves the model unchanged
        when that class of transformation is removed.
      - MASK: control points that cannot deform a masked voxel, found by evaluating the spline, have
        no effect on the pose or the number of modes.
      - PENALTY: the penalty is evaluated from its definition at the estimated weights, which have to give a
        smaller value than any others. Its gradient is compared to central differences, which are exact for a
        quadratic function. The model is built with a mask, so that its modes are not orthogonal.
      - GRADIENT: the projected gradient is compared to finite differences of a linear function of the
        generated grid.

    Every case runs in 2D and 3D, with an identity and an anisotropic orientation. The grids are in
    single precision with coordinates of up to about 60 mm, so one rounding is about 4e-6 mm; the
    tolerance of 1e-3 mm leaves room for the rounding of the estimated pose.
*/

using Catch::Matchers::ContainsSubstring;
using Field = vector<double>;

namespace {

constexpr double kTolerance = 1e-3;

struct Geometry {
    std::string name;
    NiftiImage reference;
    NiftiImage grid; // identity transformation
};

vector<Geometry> MakeGeometries() {
    vector<Geometry> geometries;
    for (const int dim: {2, 3}) {
        for (const bool anisotropic: {false, true}) {
            NiftiImage reference(vector<NiftiImage::dim_t>(dim, 22), NIFTI_TYPE_FLOAT32);
            if (anisotropic)
                setAnisotropicSform(reference);
            else
                setIdentitySform(reference);
            NiftiImage grid = CreateControlPointGrid(reference, kProductionGridSpacing);
            geometries.push_back({std::to_string(dim) + "D " + (anisotropic ? "anisotropic" : "identity"),
                                  std::move(reference), std::move(grid)});
        }
    }
    return geometries;
}

Field RandomField(const size_t size, const double amplitude, std::mt19937& gen) {
    std::uniform_real_distribution<double> distr(-amplitude, amplitude);
    Field field(size);
    for (auto& value: field)
        value = distr(gen);
    return field;
}

double Dot(const Field& a, const Field& b) { return std::inner_product(a.begin(), a.end(), b.begin(), 0.0); }

Field ToField(const NiftiImage& image, const size_t volume = 0) {
    const size_t size = image.nVoxelsPerVolume() * image->nu;
    const auto ptr = image.data();
    Field field(size);
    for (size_t i = 0; i < size; ++i)
        field[i] = static_cast<double>(ptr[volume * size + i]);
    return field;
}

NiftiImage AddField(const NiftiImage& grid, const Field& field, const double weight = 1) {
    NiftiImage result(grid);
    auto ptr = result.data();
    for (size_t i = 0; i < field.size(); ++i)
        ptr[i] = static_cast<double>(ptr[i]) + weight * field[i];
    return result;
}

vector<NiftiImage> MakeRandomGrids(const NiftiImage& grid, const size_t number, std::mt19937& gen) {
    vector<NiftiImage> grids;
    for (size_t n = 0; n < number; ++n)
        grids.push_back(AddField(grid, RandomField(grid.nVoxels(), 1.5, gen)));
    return grids;
}

mat44 MakeRigid(const bool is3d, const float angle, const float translation) {
    mat44 rotationZ, rotationX;
    Mat44Eye(&rotationZ);
    Mat44Eye(&rotationX);
    rotationZ.m[0][0] = rotationZ.m[1][1] = cos(angle);
    rotationZ.m[1][0] = sin(angle);
    rotationZ.m[0][1] = -sin(angle);
    rotationZ.m[0][3] = translation;
    rotationZ.m[1][3] = -2 * translation;
    if (is3d) {
        rotationX.m[1][1] = rotationX.m[2][2] = cos(0.7f * angle);
        rotationX.m[2][1] = sin(0.7f * angle);
        rotationX.m[1][2] = -sin(0.7f * angle);
        rotationZ.m[2][3] = 0.5f * translation;
    }
    return rotationZ * rotationX;
}

double MaxDifference(const Field& a, const Field& b, const double sign = 1) {
    REQUIRE(a.size() == b.size());
    double difference = 0;
    for (size_t i = 0; i < a.size(); ++i)
        difference = std::max(difference, std::abs(a[i] - sign * b[i]));
    return difference;
}

// The sign of a mode is arbitrary
void RequireSameModel(const ShapeModel& model, const ShapeModel& expected) {
    REQUIRE(model.GetModeNumber() == expected.GetModeNumber());
    for (size_t k = 0; k <= model.GetModeNumber(); ++k) {
        const Field volume = ToField(model.GetImage(), k);
        const Field expectedVolume = ToField(expected.GetImage(), k);
        const double sign = k > 0 && Dot(volume, expectedVolume) < 0 ? -1 : 1;
        INFO("volume " << k);
        REQUIRE(MaxDifference(volume, expectedVolume, sign) < kTolerance);
    }
}

} // namespace

TEST_CASE("Shape model recovers planted modes", "[unit]") {
    // Orthogonal, zero-mean and of unit variance over the five grids
    const double scores[2][5]{{-sqrt(1.6), -sqrt(.4), 0, sqrt(.4), sqrt(1.6)},
                              {sqrt(8. / 7), -sqrt(2. / 7), -sqrt(8. / 7), -sqrt(2. / 7), sqrt(8. / 7)}};
    const double deviations[2]{20, 8};

    for (auto&& [name, reference, grid]: MakeGeometries()) {
        SECTION(name) {
            std::mt19937 gen(0);
            const NiftiImage mean = AddField(grid, RandomField(grid.nVoxels(), 2, gen));
            Field directions[2]{RandomField(grid.nVoxels(), 1, gen), RandomField(grid.nVoxels(), 1, gen)};
            const double overlap = Dot(directions[0], directions[1]) / Dot(directions[0], directions[0]);
            for (size_t i = 0; i < directions[1].size(); ++i)
                directions[1][i] -= overlap * directions[0][i];
            for (int k = 0; k < 2; ++k) {
                const double norm = sqrt(Dot(directions[k], directions[k]));
                for (auto& value: directions[k])
                    value *= deviations[k] / norm;
            }

            vector<NiftiImage> grids;
            for (int n = 0; n < 5; ++n)
                grids.push_back(AddField(AddField(mean, directions[0], scores[0][n]), directions[1], scores[1][n]));
            // Grids can be stored in either precision
            reg_tools_changeDatatype<double>(grids[2]);

            const ShapeModel model(grids, ShapeModel::Pose::None);
            REQUIRE(model.GetModeNumber() == 2);
            REQUIRE(MaxDifference(ToField(model.GetImage()), ToField(mean)) < kTolerance);
            for (int k = 0; k < 2; ++k) {
                const Field mode = ToField(model.GetImage(), k + 1);
                REQUIRE(MaxDifference(mode, directions[k], Dot(mode, directions[k]) < 0 ? -1 : 1) < kTolerance);
            }

            const ShapeModel truncated(grids, ShapeModel::Pose::None, {}, 1);
            REQUIRE(truncated.GetModeNumber() == 1);
            REQUIRE(MaxDifference(ToField(truncated.GetImage(), 1), ToField(model.GetImage(), 1)) == 0);
        }
    }
}

TEST_CASE("Shape model reproduces its training grids", "[unit]") {
    for (auto&& [name, reference, grid]: MakeGeometries()) {
        SECTION(name) {
            std::mt19937 gen(1);
            const vector<NiftiImage> grids = MakeRandomGrids(grid, 4, gen);
            const ShapeModel model(grids, ShapeModel::Pose::None);
            REQUIRE(model.GetModeNumber() == 3);

            NiftiImage generated = model.CreateGrid();
            const Field mean = ToField(generated);
            REQUIRE(generated->intent_p1 == CUB_SPLINE_GRID);
            REQUIRE(generated.nVoxels() == grid.nVoxels());
            for (const NiftiImage& trainingGrid: grids) {
                const Field target = ToField(trainingGrid);
                vector<float> weights;
                for (size_t k = 1; k <= model.GetModeNumber(); ++k) {
                    const Field mode = ToField(model.GetImage(), k);
                    weights.push_back(static_cast<float>((Dot(mode, target) - Dot(mode, mean)) / Dot(mode, mode)));
                }
                model.UpdateGrid(weights, generated);
                REQUIRE(MaxDifference(ToField(generated), mean) > 0.1);
                REQUIRE(MaxDifference(ToField(generated), target) < kTolerance);
            }
        }
    }
}

TEST_CASE("Shape model removes the pose of its training grids", "[unit]") {
    for (auto&& [name, reference, grid]: MakeGeometries()) {
        const bool is3d = grid->nz > 1;
        std::mt19937 gen(2);
        const vector<NiftiImage> grids = MakeRandomGrids(grid, 4, gen);

        SECTION(name + " rigid") {
            vector<NiftiImage> movedGrids = grids;
            for (int n = 0; n < 4; ++n)
                ApplyAffineToGrid(movedGrids[n], MakeRigid(is3d, 0.2f * n - 0.3f, 3.f * n - 4.f));
            RequireSameModel(ShapeModel(movedGrids), ShapeModel(grids));
        }
        SECTION(name + " affine") {
            vector<NiftiImage> movedGrids = grids;
            for (int n = 0; n < 4; ++n)
                ApplyAffineToGrid(movedGrids[n],
                                  makeRotationScalingAffine(is3d, 0.2f * n - 0.3f, {1.f * n, -2.f, 3.f}));
            RequireSameModel(ShapeModel(movedGrids, ShapeModel::Pose::Affine),
                             ShapeModel(grids, ShapeModel::Pose::Affine));
        }
        SECTION(name + " single voxel mask") {
            // The support of one voxel is enough to estimate either pose, even at the corner of the image
            NiftiImage mask(reference, NiftiImage::Copy::ImageInfoAndAllocData);
            mask.data()[0] = 1;
            for (const auto pose: {ShapeModel::Pose::Rigid, ShapeModel::Pose::Affine}) {
                vector<NiftiImage> movedGrids = grids;
                for (int n = 0; n < 4; ++n)
                    ApplyAffineToGrid(movedGrids[n], MakeRigid(is3d, 0.2f * n - 0.3f, 3.f * n - 4.f));
                RequireSameModel(ShapeModel(movedGrids, pose, mask), ShapeModel(grids, pose, mask));
            }
        }
        SECTION(name + " size") {
            // Size is part of the shape unless an affine is removed
            vector<NiftiImage> scaledGrids(3, grid);
            for (int n = 0; n < 3; ++n) {
                mat44 scaling;
                Mat44Eye(&scaling);
                for (int d = 0; d < (is3d ? 3 : 2); ++d)
                    scaling.m[d][d] = 0.9f + 0.1f * n;
                ApplyAffineToGrid(scaledGrids[n], scaling);
            }
            REQUIRE(ShapeModel(scaledGrids).GetModeNumber() == 1);
            REQUIRE_THROWS_WITH(ShapeModel(scaledGrids, ShapeModel::Pose::Affine), ContainsSubstring("do not differ"));
        }
    }
}

TEST_CASE("Shape model ignores control points outside the mask", "[unit]") {
    for (auto&& [name, reference, grid]: MakeGeometries()) {
        SECTION(name) {
            NiftiImage mask(reference, NiftiImage::Copy::ImageInfoAndAllocData);
            auto maskPtr = mask.data();
            for (size_t i = 0; i < mask.nVoxels(); ++i)
                maskPtr[i] = i % mask->nx < 7 ? 1 : 0;

            // Find the control points that deform a masked voxel. The displacement is large because the
            // smallest non-zero weight, at the corner of the support, is only about 2e-9 in 3D
            const size_t nodeNumber = grid.nVoxelsPerVolume();
            const NiftiImage identityField = CreateDeformationField(reference);
            NiftiImage field(identityField);
            vector<bool> inside(nodeNumber);
            for (size_t node = 0; node < nodeNumber; ++node) {
                NiftiImage moved(grid);
                moved.data()[node] = static_cast<float>(moved.data()[node]) + 1e6f;
                reg_spline_getDeformationField(moved, field);
                const auto fieldPtr = field.data(), identityPtr = identityField.data();
                for (size_t i = 0; i < mask.nVoxels() && !inside[node]; ++i)
                    inside[node] =
                        static_cast<float>(maskPtr[i]) != 0 &&
                        std::abs(static_cast<float>(fieldPtr[i]) - static_cast<float>(identityPtr[i])) > 1e-3f;
            }
            const size_t insideNumber = std::count(inside.begin(), inside.end(), true);
            REQUIRE(insideNumber > 0);
            REQUIRE(insideNumber < nodeNumber);

            std::mt19937 gen(3);
            const Field shape = RandomField(grid.nVoxels(), 1.5, gen);
            vector<NiftiImage> grids, disturbedGrids;
            for (int n = 0; n < 4; ++n) {
                Field background = RandomField(grid.nVoxels(), 5, gen);
                for (size_t i = 0; i < background.size(); ++i)
                    if (inside[i % nodeNumber])
                        background[i] = 0;
                grids.push_back(AddField(grid, shape, n));
                disturbedGrids.push_back(AddField(grids.back(), background));
            }

            const ShapeModel expected(grids, ShapeModel::Pose::None, mask);
            const ShapeModel model(disturbedGrids, ShapeModel::Pose::None, mask);
            REQUIRE(expected.GetModeNumber() == 1);
            REQUIRE(model.GetModeNumber() == 1);
            REQUIRE(ShapeModel(disturbedGrids, ShapeModel::Pose::None).GetModeNumber() == 3);

            // The pose is not affected either
            const ShapeModel expectedRigid(grids, ShapeModel::Pose::Rigid, mask);
            const ShapeModel modelRigid(disturbedGrids, ShapeModel::Pose::Rigid, mask);
            REQUIRE(modelRigid.GetModeNumber() == expectedRigid.GetModeNumber());
            const Field mean = ToField(modelRigid.GetImage()), expectedMean = ToField(expectedRigid.GetImage());
            for (size_t i = 0; i < mean.size(); ++i)
                if (inside[i % nodeNumber])
                    REQUIRE(std::abs(mean[i] - expectedMean[i]) < kTolerance);

            // Every control point that deforms the masked region counts
            for (size_t node = 0; node < nodeNumber; ++node) {
                if (!inside[node])
                    continue;
                vector<NiftiImage> nodeGrids(2, grid);
                nodeGrids[1].data()[node] = static_cast<float>(nodeGrids[1].data()[node]) + 1.f;
                REQUIRE(ShapeModel(nodeGrids, ShapeModel::Pose::None, mask).GetModeNumber() == 1);
            }
        }
    }
}

TEST_CASE("Shape model gradient matches finite differences", "[unit]") {
    for (auto&& [name, reference, grid]: MakeGeometries()) {
        SECTION(name) {
            std::mt19937 gen(4);
            const ShapeModel model(MakeRandomGrids(grid, 4, gen));
            const NiftiImage gridGradient =
                AddField(NiftiImage(model.CreateGrid(), NiftiImage::Copy::ImageInfoAndAllocData),
                         RandomField(grid.nVoxels(), 1, gen));
            const Field coefficients = ToField(gridGradient);
            const vector<float> gradient = model.ProjectGradient(gridGradient);
            REQUIRE(gradient.size() == model.GetModeNumber());

            NiftiImage generated = model.CreateGrid();
            for (size_t k = 0; k < gradient.size(); ++k) {
                // The function is linear, so a large step adds no error and limits the rounding
                vector<float> weights{0.5f, -1.f, 2.f};
                weights[k] += 1;
                model.UpdateGrid(weights, generated);
                const double plus = Dot(coefficients, ToField(generated));
                weights[k] -= 2;
                model.UpdateGrid(weights, generated);
                const double minus = Dot(coefficients, ToField(generated));
                REQUIRE(std::abs(gradient[k]) > 100 * kTolerance);
                REQUIRE(std::abs(gradient[k] - (plus - minus) / 2) < kTolerance);
            }
        }
    }
}

TEST_CASE("Shape model composes with a pose", "[unit]") {
    for (auto&& [name, reference, grid]: MakeGeometries()) {
        SECTION(name) {
            std::mt19937 gen(5);
            ShapeModel model(MakeRandomGrids(grid, 4, gen));
            const vector<float> weights{0.5f, -1.f, 2.f};
            NiftiImage expected = model.CreateGrid(), generated = model.CreateGrid();
            model.UpdateGrid(weights, expected);
            const mat44 pose = makeRotationScalingAffine(grid->nz > 1, 0.3f, {5.f, -7.f, 9.f});
            ApplyAffineToGrid(expected, pose);

            model.ApplyPose(pose);
            model.UpdateGrid(weights, generated);
            REQUIRE(MaxDifference(ToField(generated), ToField(expected)) < kTolerance);
        }
    }
}

TEST_CASE("Shape model survives a round trip to disk", "[unit]") {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto path = std::filesystem::temp_directory_path() / ("niftyreg_shape_model_" + std::to_string(stamp) + "_" +
                                                                std::to_string(std::random_device{}()) + ".nii.gz");

    for (auto&& [name, reference, grid]: MakeGeometries()) {
        SECTION(name) {
            std::mt19937 gen(6);
            const ShapeModel model(MakeRandomGrids(grid, 4, gen));
            NiftiImage image(model.GetImage());
            reg_io_WriteImageFile(image, path.string().c_str());
            const NiftiImage loadedImage = reg_io_ReadImageFile(path.string().c_str());
            std::filesystem::remove(path);

            const ShapeModel loaded(loadedImage);
            REQUIRE(loaded.GetModeNumber() == 3);
            REQUIRE(CompareImages(loaded.GetImage(), model.GetImage()).max == 0);
            // The geometry has to survive too, for the model to accept the grids of the original
            NiftiImage generated = model.CreateGrid();
            REQUIRE_NOTHROW(loaded.UpdateGrid({1.f, 1.f, 1.f}, generated));
        }
    }
}

TEST_CASE("Shape model rejects invalid inputs", "[unit]") {
    for (auto&& [name, reference, grid]: MakeGeometries()) {
        SECTION(name) {
            std::mt19937 gen(7);
            const vector<NiftiImage> grids = MakeRandomGrids(grid, 3, gen);
            const auto requireRejected = [&grids](const std::string& message, auto&& change) {
                vector<NiftiImage> changedGrids = grids;
                change(changedGrids[1]);
                REQUIRE_THROWS_WITH(ShapeModel(changedGrids), ContainsSubstring(message));
            };

            REQUIRE_THROWS_WITH(ShapeModel(vector<NiftiImage>(1, grids[0])),
                                ContainsSubstring("At least two training grids"));
            REQUIRE_THROWS_WITH(ShapeModel(vector<NiftiImage>(2, grids[0])), ContainsSubstring("do not differ"));
            requireRejected("Training grid 2 is empty", [](NiftiImage& image) { image = NiftiImage(); });
            requireRejected("Training grid 2 is not a cubic",
                            [](NiftiImage& image) { image->intent_p1 = SPLINE_VEL_GRID; });
            requireRejected("Training grid 2 carries an affine", [](NiftiImage& image) {
                const float affine[16]{};
                image.addExtension(NiftiImage::Extension(affine, 16, NIFTI_ECODE_IGNORE));
            });
            requireRejected("Training grid 2 does not have the dimensions", [](NiftiImage& image) {
                image->nu = image->dim[5] = 1;
                image.realloc();
            });
            requireRejected("different geometries", [](NiftiImage& image) {
                image->nx = image->dim[1] = image->nx - 1;
                image.realloc();
            });
            requireRejected("different geometries", [](NiftiImage& image) { image->sto_xyz.m[0][3] += 1; });
            requireRejected("non-finite", [](NiftiImage& image) { image.data()[0] = NAN; });

            NiftiImage mask(reference, NiftiImage::Copy::ImageInfoAndAllocData);
            REQUIRE_THROWS_WITH(ShapeModel(grids, ShapeModel::Pose::Rigid, mask),
                                ContainsSubstring("does not overlap"));
            // One voxel beyond the last control point: the spline is not defined there
            NiftiImage outsideMask(mask);
            outsideMask.data()[0] = 1;
            outsideMask->sto_xyz.m[0][3] = grid->sto_xyz.m[0][3] - 0.5f * grid->dx;
            REQUIRE_THROWS_WITH(ShapeModel(grids, ShapeModel::Pose::Rigid, outsideMask),
                                ContainsSubstring("does not overlap"));
            const NiftiImage otherMask(vector<NiftiImage::dim_t>(grid->nz > 1 ? 2 : 3, 22), NIFTI_TYPE_UINT8);
            REQUIRE_THROWS_WITH(ShapeModel(grids, ShapeModel::Pose::Rigid, otherMask), ContainsSubstring("mask"));

            const ShapeModel model(grids);
            REQUIRE_THROWS_WITH(ShapeModel(NiftiImage()), ContainsSubstring("is empty"));
            REQUIRE_THROWS_WITH(ShapeModel(grids[0]), ContainsSubstring("is not a shape model"));
            NiftiImage velocityModel(model.GetImage());
            velocityModel->intent_p1 = SPLINE_VEL_GRID;
            REQUIRE_THROWS_WITH(ShapeModel(velocityModel), ContainsSubstring("is not a shape model"));
            NiftiImage doubleModel(model.GetImage());
            reg_tools_changeDatatype<double>(doubleModel);
            REQUIRE_THROWS_WITH(ShapeModel(doubleModel), ContainsSubstring("dimensions or data type"));

            NiftiImage generated = model.CreateGrid();
            REQUIRE_THROWS_WITH(model.UpdateGrid({1.f}, generated), ContainsSubstring("number of weights"));
            NiftiImage otherGrid = CreateControlPointGrid(reference, 3.f);
            REQUIRE_THROWS_WITH(model.UpdateGrid({1.f, 1.f}, otherGrid), ContainsSubstring("does not match"));
            NiftiImage emptyGrid, unallocatedGrid(generated, NiftiImage::Copy::ImageInfo);
            for (NiftiImage *invalidGrid: {&emptyGrid, &unallocatedGrid}) {
                REQUIRE_THROWS_WITH(model.UpdateGrid({1.f, 1.f}, *invalidGrid), ContainsSubstring("is empty"));
                REQUIRE_THROWS_WITH(model.ProjectGradient(*invalidGrid), ContainsSubstring("is empty"));
            }
            REQUIRE_THROWS_WITH(model.ProjectGradient(otherGrid), ContainsSubstring("does not match"));
        }
    }
}

TEST_CASE("Shape model penalises the distance to the model", "[unit]") {
    std::mt19937 gen(0);
    for (const Geometry& geometry: MakeGeometries()) {
        DYNAMIC_SECTION(geometry.name) {
            NiftiImage mask(geometry.reference);
            auto maskPtr = mask.data();
            for (size_t i = 0; i < mask.nVoxels(); ++i)
                maskPtr[i] = i < mask.nVoxels() / 3 ? 1 : 0;
            ShapeModel model(MakeRandomGrids(geometry.grid, 4, gen), ShapeModel::Pose::Rigid, mask);
            const float tolerance = 0.4f;
            model.SetTolerance(tolerance);
            const size_t modeNumber = model.GetModeNumber();
            const Field mean = ToField(model.GetImage());

            // The definition, for any weights
            const auto evaluate = [&](const NiftiImage& grid, const vector<float>& weights) {
                Field residual = ToField(grid);
                double penalty = 0;
                for (size_t i = 0; i < residual.size(); ++i)
                    residual[i] -= mean[i];
                for (size_t k = 0; k < modeNumber; ++k) {
                    const Field mode = ToField(model.GetImage(), k + 1);
                    for (size_t i = 0; i < residual.size(); ++i)
                        residual[i] -= weights[k] * mode[i];
                    penalty += Square(static_cast<double>(weights[k])) / modeNumber;
                }
                return penalty + Dot(residual, residual) / (grid.nVoxelsPerVolume() * Square(double(tolerance)));
            };

            NiftiImage grid = model.CreateGrid();
            REQUIRE(model.GetPenalty(grid) == 0);
            vector<float> weights(modeNumber, 0.7f);
            weights[0] = -1.5f;
            model.UpdateGrid(weights, grid);
            grid = AddField(grid, RandomField(grid.nVoxels(), 0.5, gen));

            const vector<float> estimated = model.EstimateWeights(grid);
            const double penalty = model.GetPenalty(grid);
            REQUIRE(std::abs(penalty - evaluate(grid, estimated)) < 1e-5 * penalty);
            for (size_t k = 0; k < modeNumber; ++k) {
                for (const float step: {-0.05f, 0.05f}) {
                    vector<float> other(estimated);
                    other[k] += step;
                    REQUIRE(evaluate(grid, other) > penalty);
                }
            }

            const float penaltyWeight = 0.3f;
            NiftiImage gradient(grid);
            auto gradientPtr = gradient.data();
            std::fill(gradientPtr.begin(), gradientPtr.end(), 1.f);
            model.AddPenaltyGradient(grid, penaltyWeight, gradient);
            const Field direction = RandomField(grid.nVoxels(), 1, gen);
            const double expected =
                (model.GetPenalty(AddField(grid, direction, 0.5)) - model.GetPenalty(AddField(grid, direction, -0.5)));
            Field added = ToField(gradient);
            for (auto& value: added)
                value -= 1;
            REQUIRE(std::abs(expected) > 1e-3);
            REQUIRE(std::abs(Dot(added, direction) - penaltyWeight * expected) < 1e-3 * std::abs(expected));
        }
    }
}

TEST_CASE("Shape model refuses to compute a penalty without a tolerance", "[validation]") {
    std::mt19937 gen(0);
    const Geometry geometry = std::move(MakeGeometries().front());
    ShapeModel model(MakeRandomGrids(geometry.grid, 3, gen));
    REQUIRE_THROWS_WITH(model.GetPenalty(geometry.grid), ContainsSubstring("has not been set"));
    REQUIRE_THROWS_WITH(model.SetTolerance(0), ContainsSubstring("has to be positive"));
}
