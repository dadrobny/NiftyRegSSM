#pragma once

#include "_reg_tools.h"

/**
 * @brief Statistical shape model of cubic B-spline control point grids
 *
 * A grid is described as mean + sum_k weights[k] * mode[k], where each mode is scaled by its standard
 * deviation over the training grids. The model is held in one 6D image: the mean positions come first
 * along the 6th dimension and the modes follow, so that each volume has the layout of a grid.
 */
class ShapeModel {
  public:
    enum class Pose { None, Rigid, Affine };

    /**
     * @brief Build a model from the grids that register one reference image to each training image
     * @param grids Training grids, all with the same geometry
     * @param pose Transformation removed from each grid before the statistics are computed
     * @param mask Image in the reference space. If defined, only the control points that influence its
     * non-zero voxels are used to estimate the pose and the modes
     * @param maxModeNumber Largest number of modes to keep; 0 keeps every mode with a meaningful variance
     */
    explicit ShapeModel(const vector<NiftiImage>& grids, const Pose pose = Pose::Rigid, const NiftiImage& mask = {},
                        const size_t maxModeNumber = 0);
    /// @brief Use a model image, as returned by GetImage()
    explicit ShapeModel(const NiftiImage& modelImage);

    const NiftiImage& GetImage() const { return model; }
    size_t GetModeNumber() const { return model->nv - 1; }

    /// @brief Create the mean control point grid
    NiftiImage CreateGrid() const;
    /// @brief Set the control points of a grid created by CreateGrid() from the mode weights
    void UpdateGrid(const vector<float>& weights, NiftiImage& grid) const;
    /// @brief Compute the gradient of the mode weights from the gradient of the control points
    vector<float> ProjectGradient(const NiftiImage& gridGradient) const;
    /// @brief Compose the model with an affine, so that it generates pose * grid
    void ApplyPose(const mat44& pose);

    /**
     * @brief Set the typical distance in mm between a control point and the model. Has to be called before the
     * functions below, and again if the pose changes
     *
     * The penalty of a grid is the smallest value over the weights of
     * sum_k weights[k]^2 / modeNumber + |grid - model(weights)|^2 / (nodeNumber * tolerance^2)
     */
    void SetTolerance(const float tolerance);
    /// @brief Find the weights that minimise the penalty of a grid
    vector<float> EstimateWeights(const NiftiImage& grid) const;
    double GetPenalty(const NiftiImage& grid) const;
    /// @brief Add the gradient of the penalty, multiplied by a weight, to the gradient of the control points
    void AddPenaltyGradient(const NiftiImage& grid, const float penaltyWeight, NiftiImage& gridGradient) const;

  private:
    NiftiImage model;
    double residualScale = 0;    // 1 / (nodeNumber * tolerance^2)
    vector<double> weightSolver; // maps the inner products of the modes and the deviation to the weights

    size_t GetDofNumber() const { return model.nVoxelsPerVolume() * model->nu; }
    void CheckGrid(const NiftiImage& grid) const;
    void SplitDeviation(const NiftiImage& grid, vector<double>& weights, vector<double>& residual) const;
};
