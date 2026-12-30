#include "_reg_f3d_ssm.h"
#include "F3dContent.h"

/* *************************************************************** */
// The spline evaluation relies on the image headers only: the first voxel is on the second node of a grid aligned
// with the image
static void CheckGridCoversImage(const NiftiImage& grid, const NiftiImage& image) {
    const mat44& gridMatrix = grid->sform_code > 0 ? grid->sto_xyz : grid->qto_xyz;
    const mat44& imageMatrix = image->sform_code > 0 ? image->sto_xyz : image->qto_xyz;
    const mat44 voxelToGrid = nifti_mat44_inverse(gridMatrix) * imageMatrix;
    // corner 0 is the first voxel and corner d is the last voxel along the dth axis
    for (int corner = 0; corner <= grid->nu; ++corner) {
        float voxel[3]{}, position[3];
        if (corner > 0)
            voxel[corner - 1] = static_cast<float>(image->dim[corner] - 1);
        Mat44Mul(voxelToGrid, voxel, position);
        for (int d = 0; d < grid->nu; ++d) {
            const float expected = 1 + voxel[d] * image->pixdim[d + 1] / grid->pixdim[d + 1];
            if (!(fabs(position[d] - expected) < 0.01f) || Floor<int>(expected) + 2 >= grid->dim[d + 1])
                NR_FATAL_ERROR("The shape model does not match the space of the reference image");
        }
    }
}
/* *************************************************************** */
reg_f3d_ssm::reg_f3d_ssm(int refTimePoints, int floTimePoints, const ShapeModel& shapeModel):
    reg_f3d<float>(refTimePoints, floTimePoints),
    model(shapeModel),
    modeWeights(shapeModel.GetModeNumber()),
    modeWeightGradient(shapeModel.GetModeNumber()) {
    gridRefinement = false;
    NR_FUNC_CALLED();
}
/* *************************************************************** */
void reg_f3d_ssm::CheckParameters() {
    reg_f3d<float>::CheckParameters();

    reg_checkSameDimensionality(inputReference, "reference image", model.GetImage(), "shape model");
    if (jacobianLogWeight > 0)
        NR_FATAL_ERROR("The Jacobian penalty term can't be used with a shape model, as it corrects folding by moving "
                       "control points individually");
    if (!optimiseX || !optimiseY || !optimiseZ)
        NR_FATAL_ERROR("The optimisation can't be restricted to some axes with a shape model");
    if (!maskImage)
        NR_WARN_WFCT("The gradient is unreliable when the modes move the border of the images; a reference mask that "
                     "excludes the border is recommended");
    NR_FUNC_CALLED();
}
/* *************************************************************** */
void reg_f3d_ssm::Initialise() {
    if (initialised)
        return;

    if (inputControlPointGrid)
        NR_FATAL_ERROR("An input control point grid can't be used with a shape model, which defines the grid");
    if (affineTransformation)
        model.ApplyPose(*affineTransformation);
    inputControlPointGrid = model.CreateGrid();
    reg_f3d<float>::Initialise();
    // The final warping uses the input image, which the pyramid leaves out if the last levels are not performed
    CheckGridCoversImage(controlPointGrid, inputReference);
    for (const NiftiImage& reference: referencePyramid)
        CheckGridCoversImage(controlPointGrid, reference);
    NR_FUNC_CALLED();
}
/* *************************************************************** */
void reg_f3d_ssm::UpdateControlPointGrid() {
    F3dContent& content = dynamic_cast<F3dContent&>(*con);
    model.UpdateGrid(modeWeights, content.F3dContent::GetControlPointGrid());
    // Update the changes for GPU
    content.UpdateControlPointGrid();
}
/* *************************************************************** */
void reg_f3d_ssm::SetOptimiser() {
    // There are few weights, so they are optimised on the CPU on every platform
    if (useConjGradient)
        optimiser.reset(new ConjugateGradient<float>());
    else
        optimiser.reset(new Optimiser<float>());
    optimiser->Initialise(modeWeights.size(), 1, true, true, true, maxIterationNumber, 0, this, modeWeights.data(),
                          modeWeightGradient.data(), 0, nullptr, nullptr);
    NR_FUNC_CALLED();
}
/* *************************************************************** */
double reg_f3d_ssm::GetObjectiveFunctionValue() {
    UpdateControlPointGrid();
    return reg_f3d<float>::GetObjectiveFunctionValue();
}
/* *************************************************************** */
void reg_f3d_ssm::GetObjectiveFunctionGradient() {
    UpdateControlPointGrid();
    reg_f3d<float>::GetObjectiveFunctionGradient();
    if (!useApproxGradient) {
        // The optimiser points to the elements of modeWeightGradient, so they are changed in place
        const vector<float> gradient =
            model.ProjectGradient(dynamic_cast<F3dContent&>(*con).GetTransformationGradient());
        std::copy(gradient.begin(), gradient.end(), modeWeightGradient.begin());
    }
    NR_FUNC_CALLED();
}
/* *************************************************************** */
void reg_f3d_ssm::GetApproximatedGradient() {
    constexpr float eps = 0.01f; // in standard deviations
    for (size_t k = 0; k < modeWeights.size(); ++k) {
        const float currentValue = modeWeights[k];
        modeWeights[k] = currentValue + eps;
        const double valPlus = GetObjectiveFunctionValue();
        modeWeights[k] = currentValue - eps;
        const double valMinus = GetObjectiveFunctionValue();
        modeWeights[k] = currentValue;
        modeWeightGradient[k] = static_cast<float>((valMinus - valPlus) / (2 * eps));
    }
    NR_FUNC_CALLED();
}
/* *************************************************************** */
float reg_f3d_ssm::NormaliseGradient() {
    float maxGradient = 0;
    for (const float value: modeWeightGradient)
        maxGradient = std::max(maxGradient, fabs(value));
    if (!(maxGradient > 0))
        return 0;

    // As for the control points, a step of 1 along the gradient moves the grid by at most 1 mm
    for (float& value: modeWeightGradient)
        value /= maxGradient;
    NiftiImage displacement = model.CreateGrid();
    const NiftiImage mean(displacement);
    model.UpdateGrid(modeWeightGradient, displacement);
    reg_tools_subtractImageFromImage(displacement, mean, displacement);
    const float maxLength = reg_getMaximalLength<float>(displacement, true, true, displacement->nz > 1);
    for (float& value: modeWeightGradient)
        value /= maxLength;

    NR_FUNC_CALLED();
    return maxGradient * maxLength;
}
/* *************************************************************** */
void reg_f3d_ssm::UpdateParameters(float scale) {
    const float *bestWeights = optimiser->GetBestDof();
    for (size_t k = 0; k < modeWeights.size(); ++k)
        modeWeights[k] = bestWeights[k] + scale * modeWeightGradient[k];
    NR_FUNC_CALLED();
}
/* *************************************************************** */
void reg_f3d_ssm::CorrectTransformation() {
    // The optimiser has restored the best weights but not their control point grid
    UpdateControlPointGrid();
    NR_FUNC_CALLED();
}
/* *************************************************************** */
