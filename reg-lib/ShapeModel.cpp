#include "ShapeModel.h"
#include "Eigen/Core"
#include "Eigen/Eigenvalues"
#include <array>
#include <numeric>

/* *************************************************************** */
static constexpr char modelIntentName[] = "NREG_SSM";
/* *************************************************************** */
static const mat44& GetVoxelToWorld(const NiftiImage& image) {
    return image->sform_code > 0 ? image->sto_xyz : image->qto_xyz;
}
/* *************************************************************** */
static bool HaveSameGeometry(const NiftiImage& image1, const NiftiImage& image2) {
    if (image1->nx != image2->nx || image1->ny != image2->ny || image1->nz != image2->nz || image1->nu != image2->nu)
        return false;
    // The tolerance only absorbs the rounding of the header
    const float tolerance = 1e-3f * image1->dx;
    const mat44& matrix1 = GetVoxelToWorld(image1);
    const mat44& matrix2 = GetVoxelToWorld(image2);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 4; ++j)
            if (!(fabs(matrix1.m[i][j] - matrix2.m[i][j]) <= tolerance))
                return false;
    return true;
}
/* *************************************************************** */
static void CheckTrainingGrid(const NiftiImage& grid, const NiftiImage& firstGrid, const size_t index) {
    const std::string name = "Training grid " + std::to_string(index + 1);
    if (!grid || !grid->data)
        NR_FATAL_ERROR(name + " is empty");
    if (grid->intent_p1 != CUB_SPLINE_GRID)
        NR_FATAL_ERROR(name + " is not a cubic B-spline control point grid");
    if (grid->num_ext > 0)
        NR_FATAL_ERROR(name + " carries an affine extension, which is not supported");
    if (grid->nt != 1 || grid->nv != 1 || grid->nu != (grid->nz > 1 ? 3 : 2))
        NR_FATAL_ERROR(name + " does not have the dimensions of a control point grid");
    if (!HaveSameGeometry(grid, firstGrid))
        NR_FATAL_ERROR(name + " and training grid 1 have different geometries");
}
/* *************************************************************** */
// Apply an affine to positions, or its linear part only to displacements
static void TransformVectors(float *data, const size_t nodeNumber, const int dim, mat44 matrix, const bool isPosition) {
    if (!isPosition)
        for (int i = 0; i < 3; ++i)
            matrix.m[i][3] = 0;
    for (size_t i = 0; i < nodeNumber; ++i) {
        float in[3]{}, out[3];
        for (int d = 0; d < dim; ++d)
            in[d] = data[d * nodeNumber + i];
        Mat44Mul(matrix, in, out);
        for (int d = 0; d < dim; ++d)
            data[d * nodeNumber + i] = out[d];
    }
}
/* *************************************************************** */
static vector<bool> SelectNodes(const NiftiImage& grid, const NiftiImage& mask) {
    if (!mask)
        return vector<bool>(grid.nVoxelsPerVolume(), true);
    reg_checkSameDimensionality(mask, "mask", grid, "control point grid");

    vector<bool> selected(grid.nVoxelsPerVolume(), false);
    const mat44 voxelToGrid = nifti_mat44_inverse(GetVoxelToWorld(grid)) * GetVoxelToWorld(mask);
    const int gridDims[3]{grid->nx, grid->ny, grid->nz};
    const auto maskPtr = mask.data();
    size_t voxel = 0;
    for (int z = 0; z < mask->nz; ++z) {
        for (int y = 0; y < mask->ny; ++y) {
            for (int x = 0; x < mask->nx; ++x, ++voxel) {
                if (static_cast<float>(maskPtr[voxel]) == 0)
                    continue;
                const float position[3]{static_cast<float>(x), static_cast<float>(y), static_cast<float>(z)};
                float gridPosition[3];
                Mat44Mul(voxelToGrid, position, gridPosition);
                // A cubic B-spline depends on the four nearest control points along each axis. Voxels outside the
                // grid are ignored, so each one used selects enough control points to estimate any pose
                int first[3]{}, last[3]{};
                bool isInside = true;
                for (int d = 0; d < grid->nu; ++d) {
                    const int node = Floor<int>(gridPosition[d]);
                    isInside = isInside && node >= 0 && node < gridDims[d] - 1;
                    first[d] = std::max(node - 1, 0);
                    last[d] = std::min(node + 2, gridDims[d] - 1);
                }
                if (!isInside)
                    continue;
                for (int k = first[2]; k <= last[2]; ++k)
                    for (int j = first[1]; j <= last[1]; ++j)
                        for (int i = first[0]; i <= last[0]; ++i)
                            selected[(static_cast<size_t>(k) * gridDims[1] + j) * gridDims[0] + i] = true;
            }
        }
    }
    if (std::find(selected.begin(), selected.end(), true) == selected.end())
        NR_FATAL_ERROR("The mask does not overlap the control point grids");
    return selected;
}
/* *************************************************************** */
static void RemovePose(NiftiImage& grid, const vector<bool>& selected, const ShapeModel::Pose pose) {
    if (pose == ShapeModel::Pose::None)
        return;
    const size_t nodeNumber = grid.nVoxelsPerVolume();
    const int dim = grid->nu;
    float *gridPtr = static_cast<float *>(grid->data);

    NiftiImage identity(grid, NiftiImage::Copy::ImageInfoAndAllocData);
    reg_getDeformationFromDisplacement(identity);
    const float *identityPtr = static_cast<float *>(identity->data);

    vector<std::array<float, 3>> from, to;
    for (size_t i = 0; i < nodeNumber; ++i) {
        if (!selected[i])
            continue;
        from.push_back({});
        to.push_back({});
        for (int d = 0; d < dim; ++d) {
            from.back()[d] = identityPtr[d * nodeNumber + i];
            to.back()[d] = gridPtr[d * nodeNumber + i];
        }
    }
    vector<const float *> fromPtr, toPtr;
    for (size_t i = 0; i < from.size(); ++i) {
        fromPtr.push_back(from[i].data());
        toPtr.push_back(to[i].data());
    }

    mat44 matrix;
    if (pose == ShapeModel::Pose::Rigid)
        EstimateRigidLeastSquares(fromPtr.data(), toPtr.data(), fromPtr.size(), dim, &matrix);
    else
        EstimateAffineLeastSquares(fromPtr.data(), toPtr.data(), fromPtr.size(), dim, &matrix);
    TransformVectors(gridPtr, nodeNumber, dim, nifti_mat44_inverse(matrix), true);
}
/* *************************************************************** */
ShapeModel::ShapeModel(const vector<NiftiImage>& grids, const Pose pose, const NiftiImage& mask,
                       const size_t maxModeNumber) {
    if (grids.size() < 2)
        NR_FATAL_ERROR("At least two training grids are required to build a shape model");
    for (size_t n = 0; n < grids.size(); ++n)
        CheckTrainingGrid(grids[n], grids[0], n);

    const Eigen::Index gridNumber = static_cast<Eigen::Index>(grids.size());
    const size_t nodeNumber = grids[0].nVoxelsPerVolume();
    const Eigen::Index dofNumber = static_cast<Eigen::Index>(nodeNumber * grids[0]->nu);
    const vector<bool> selected = SelectNodes(grids[0], mask);

    Eigen::MatrixXd deviations(dofNumber, gridNumber);
    for (Eigen::Index n = 0; n < gridNumber; ++n) {
        NiftiImage grid = grids[n];
        reg_tools_changeDatatype<float>(grid);
        RemovePose(grid, selected, pose);
        deviations.col(n) = Eigen::Map<Eigen::VectorXf>(static_cast<float *>(grid->data), dofNumber).cast<double>();
    }
    const Eigen::VectorXd mean = deviations.rowwise().mean();
    deviations.colwise() -= mean;

    // The N x N matrix of inner products has the same non-zero eigenvalues as the covariance matrix, whose
    // size is the number of control point coordinates
    Eigen::VectorXd nodeWeights(dofNumber);
    for (Eigen::Index i = 0; i < dofNumber; ++i)
        nodeWeights[i] = selected[i % nodeNumber] ? 1 : 0;
    const Eigen::MatrixXd innerProducts =
        deviations.transpose() * nodeWeights.asDiagonal() * deviations / double(gridNumber - 1);
    if (!innerProducts.allFinite())
        NR_FATAL_ERROR("The training grids contain non-finite values");
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(innerProducts);
    const Eigen::VectorXd& variances = solver.eigenvalues(); // in increasing order

    // Below these variances, the modes only describe the rounding of the single-precision grids
    const double largestVariance = variances[gridNumber - 1];
    if (largestVariance <= Square(1e-4 * grids[0]->dx) * nodeWeights.sum())
        NR_FATAL_ERROR("The training grids do not differ once their pose is removed");
    Eigen::Index modeNumber = (variances.array() > 1e-8 * largestVariance).count();
    if (maxModeNumber > 0)
        modeNumber = std::min(modeNumber, static_cast<Eigen::Index>(maxModeNumber));

    model = NiftiImage(grids[0], NiftiImage::Copy::ImageInfo);
    model->datatype = NIFTI_TYPE_FLOAT32;
    model->nbyper = sizeof(float);
    model->ndim = model->dim[0] = 6;
    model->nv = model->dim[6] = static_cast<int>(modeNumber + 1);
    model->dv = model->pixdim[6] = 1;
    model.realloc();
    model.setIntentName(modelIntentName);

    Eigen::Map<Eigen::MatrixXf> volumes(static_cast<float *>(model->data), dofNumber, modeNumber + 1);
    volumes.col(0) = mean.cast<float>();
    for (Eigen::Index k = 0; k < modeNumber; ++k)
        volumes.col(k + 1) =
            (deviations * solver.eigenvectors().col(gridNumber - 1 - k) / sqrt(double(gridNumber - 1))).cast<float>();
}
/* *************************************************************** */
ShapeModel::ShapeModel(const NiftiImage& modelImage): model(modelImage) {
    if (!model || !model->data)
        NR_FATAL_ERROR("The shape model is empty");
    if (strcmp(model->intent_name, modelIntentName) != 0 || model->intent_p1 != CUB_SPLINE_GRID)
        NR_FATAL_ERROR("The image is not a shape model of cubic B-spline control point grids");
    if (model->nt != 1 || model->nu != (model->nz > 1 ? 3 : 2) || model->nv < 2 ||
        model->datatype != NIFTI_TYPE_FLOAT32)
        NR_FATAL_ERROR("The shape model does not have the expected dimensions or data type");
}
/* *************************************************************** */
void ShapeModel::CheckGrid(const NiftiImage& grid) const {
    if (!grid || !grid->data)
        NR_FATAL_ERROR("The control point grid is empty");
    if (!HaveSameGeometry(grid, model) || grid->datatype != NIFTI_TYPE_FLOAT32)
        NR_FATAL_ERROR("The control point grid does not match the shape model");
}
/* *************************************************************** */
NiftiImage ShapeModel::CreateGrid() const {
    NiftiImage grid(model, NiftiImage::Copy::ImageInfo);
    grid->ndim = grid->dim[0] = 5;
    grid->nv = grid->dim[6] = 1;
    grid.realloc();
    grid.setIntentName("NREG_TRANS"s);
    memcpy(grid->data, model->data, grid.totalBytes());
    return grid;
}
/* *************************************************************** */
void ShapeModel::UpdateGrid(const vector<float>& weights, NiftiImage& grid) const {
    CheckGrid(grid);
    if (weights.size() != GetModeNumber())
        NR_FATAL_ERROR("The number of weights differs from the number of modes");

    const float *modelPtr = static_cast<float *>(model->data);
    const float *weightPtr = weights.data();
    float *gridPtr = static_cast<float *>(grid->data);
    const size_t modeNumber = GetModeNumber();
#ifdef _WIN32
    long i;
    const long dofNumber = static_cast<long>(GetDofNumber());
#else
    size_t i;
    const size_t dofNumber = GetDofNumber();
#endif

#ifdef _OPENMP
#pragma omp parallel for default(none) shared(dofNumber, modeNumber, modelPtr, weightPtr, gridPtr)
#endif
    for (i = 0; i < dofNumber; ++i) {
        double value = modelPtr[i];
        for (size_t k = 0; k < modeNumber; ++k)
            value += static_cast<double>(weightPtr[k]) * modelPtr[(k + 1) * dofNumber + i];
        gridPtr[i] = static_cast<float>(value);
    }
}
/* *************************************************************** */
vector<float> ShapeModel::ProjectGradient(const NiftiImage& gridGradient) const {
    CheckGrid(gridGradient);

    vector<float> weightGradient(GetModeNumber());
    const float *modelPtr = static_cast<float *>(model->data);
    const float *gridGradientPtr = static_cast<float *>(gridGradient->data);
    float *weightGradientPtr = weightGradient.data();
    const size_t dofNumber = GetDofNumber();
    const int modeNumber = static_cast<int>(GetModeNumber());

    // Each sum is computed by one thread, so the result does not depend on the number of threads
#ifdef _OPENMP
#pragma omp parallel for default(none) shared(dofNumber, modeNumber, modelPtr, gridGradientPtr, weightGradientPtr)
#endif
    for (int k = 0; k < modeNumber; ++k) {
        const float *modePtr = &modelPtr[(k + 1) * dofNumber];
        double sum = 0;
        for (size_t i = 0; i < dofNumber; ++i)
            sum += static_cast<double>(modePtr[i]) * gridGradientPtr[i];
        weightGradientPtr[k] = static_cast<float>(sum);
    }
    return weightGradient;
}
/* *************************************************************** */
void ShapeModel::ApplyPose(const mat44& pose) {
    float *modelPtr = static_cast<float *>(model->data);
    for (size_t k = 0; k <= GetModeNumber(); ++k)
        TransformVectors(&modelPtr[k * GetDofNumber()], model.nVoxelsPerVolume(), model->nu, pose, k == 0);
}
/* *************************************************************** */
void ShapeModel::SetTolerance(const float tolerance) {
    if (!(tolerance > 0))
        NR_FATAL_ERROR("The tolerance of the shape model has to be positive");
    const Eigen::Index dofNumber = static_cast<Eigen::Index>(GetDofNumber());
    const Eigen::Index modeNumber = static_cast<Eigen::Index>(GetModeNumber());
    residualScale = 1 / (model.nVoxelsPerVolume() * Square(static_cast<double>(tolerance)));

    // The modes are only orthogonal if the model has been built without a mask
    const Eigen::Map<const Eigen::MatrixXf> modes(static_cast<float *>(model->data) + dofNumber, dofNumber, modeNumber);
    Eigen::MatrixXd system(modeNumber, modeNumber);
    for (Eigen::Index k = 0; k < modeNumber; ++k)
        for (Eigen::Index l = 0; l <= k; ++l)
            system(k, l) = system(l, k) = residualScale * modes.col(k).cast<double>().dot(modes.col(l).cast<double>()) +
                                          (k == l ? 1. / modeNumber : 0.);
    weightSolver.resize(modeNumber * modeNumber);
    Eigen::Map<Eigen::MatrixXd>(weightSolver.data(), modeNumber, modeNumber) =
        system.llt().solve(Eigen::MatrixXd::Identity(modeNumber, modeNumber)) * residualScale;
}
/* *************************************************************** */
// Split the deviation of a grid from the mean into the weights that minimise the penalty and the residual
void ShapeModel::SplitDeviation(const NiftiImage& grid, vector<double>& weights, vector<double>& residual) const {
    CheckGrid(grid);
    if (weightSolver.empty())
        NR_FATAL_ERROR("The tolerance of the shape model has not been set");

    const float *modelPtr = static_cast<float *>(model->data);
    const float *gridPtr = static_cast<float *>(grid->data);
    const size_t dofNumber = GetDofNumber();
    const int modeNumber = static_cast<int>(GetModeNumber());
    residual.resize(dofNumber);
    for (size_t i = 0; i < dofNumber; ++i)
        residual[i] = static_cast<double>(gridPtr[i]) - modelPtr[i];

    vector<double> products(modeNumber);
    double *productPtr = products.data();
    double *residualPtr = residual.data();
#ifdef _OPENMP
#pragma omp parallel for default(none) shared(dofNumber, modeNumber, modelPtr, residualPtr, productPtr)
#endif
    for (int k = 0; k < modeNumber; ++k) {
        const float *modePtr = &modelPtr[(k + 1) * dofNumber];
        double sum = 0;
        for (size_t i = 0; i < dofNumber; ++i)
            sum += modePtr[i] * residualPtr[i];
        productPtr[k] = sum;
    }

    weights.assign(modeNumber, 0);
    for (int k = 0; k < modeNumber; ++k)
        for (int l = 0; l < modeNumber; ++l)
            weights[k] += weightSolver[k * modeNumber + l] * products[l];
    for (int k = 0; k < modeNumber; ++k) {
        const float *modePtr = &modelPtr[(k + 1) * dofNumber];
        for (size_t i = 0; i < dofNumber; ++i)
            residual[i] -= weights[k] * modePtr[i];
    }
}
/* *************************************************************** */
vector<float> ShapeModel::EstimateWeights(const NiftiImage& grid) const {
    vector<double> weights, residual;
    SplitDeviation(grid, weights, residual);
    return vector<float>(weights.begin(), weights.end());
}
/* *************************************************************** */
double ShapeModel::GetPenalty(const NiftiImage& grid) const {
    vector<double> weights, residual;
    SplitDeviation(grid, weights, residual);
    return std::inner_product(weights.begin(), weights.end(), weights.begin(), 0.) / weights.size() +
           std::inner_product(residual.begin(), residual.end(), residual.begin(), 0.) * residualScale;
}
/* *************************************************************** */
void ShapeModel::AddPenaltyGradient(const NiftiImage& grid, const float penaltyWeight, NiftiImage& gridGradient) const {
    CheckGrid(gridGradient);
    vector<double> weights, residual;
    SplitDeviation(grid, weights, residual);

    // The weights minimise the penalty, so their own change does not contribute
    float *gradientPtr = static_cast<float *>(gridGradient->data);
    for (size_t i = 0; i < residual.size(); ++i)
        gradientPtr[i] += static_cast<float>(2 * penaltyWeight * residualScale * residual[i]);
}
/* *************************************************************** */
