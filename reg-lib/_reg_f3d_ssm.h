#pragma once

#include "_reg_f3d.h"
#include "ShapeModel.h"

/// @brief Free-form deformation constrained to a shape model: the weights of the modes are optimised instead of
/// the control points. The affine transformation, if any, is the pose of the model and stays fixed.
/// The control points can be set free at the last level, with a penalty on their deviation from the model.
class reg_f3d_ssm: public reg_f3d<float> {
  protected:
    ShapeModel model;
    vector<float> modeWeights;
    vector<float> modeWeightGradient;
    float modelWeight = 0;
    float modelTolerance = 0; // in mm; 0 if the last level is constrained too
    bool isGridFree = false;  // at the current level
    double currentWSsm = 0;
    double bestWSsm = 0;

    void UpdateControlPointGrid();
    double ComputeShapeModelPenaltyTerm();

    virtual void CheckParameters() override;
    virtual void Initialise() override;
    virtual float InitCurrentLevel(int) override;
    virtual void SetOptimiser() override;
    virtual double GetObjectiveFunctionValue() override;
    virtual void GetObjectiveFunctionGradient() override;
    virtual void GetApproximatedGradient() override;
    virtual float NormaliseGradient() override;
    virtual void UpdateParameters(float) override;
    virtual void UpdateBestObjFunctionValue() override;
    virtual void PrintInitialObjFunctionValue() override;
    virtual void PrintCurrentObjFunctionValue(float) override;
    virtual void CorrectTransformation() override;

  public:
    reg_f3d_ssm(int refTimePoints, int floTimePoints, const ShapeModel& shapeModel);

    /// @brief Set the weight of the penalty term, which is the mean square of the mode weights when the grid is
    /// constrained and ShapeModel::GetPenalty() when it is free
    void SetShapeModelWeight(float weight) { modelWeight = weight; }
    /// @brief Optimise the control points at the last level
    /// @param tolerance Typical distance in mm accepted between the control points and the model
    void FreeLastLevel(float tolerance);

    /// @brief Return the weight of each mode, in standard deviations. They are the closest ones if the grid is free
    const vector<float>& GetModeWeights() const { return modeWeights; }
};
