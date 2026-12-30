#pragma once

#include "_reg_f3d.h"
#include "ShapeModel.h"

/// @brief Free-form deformation constrained to a shape model: the weights of the modes are optimised instead of
/// the control points. The affine transformation, if any, is the pose of the model and stays fixed.
class reg_f3d_ssm: public reg_f3d<float> {
  protected:
    ShapeModel model;
    vector<float> modeWeights;
    vector<float> modeWeightGradient;

    void UpdateControlPointGrid();

    virtual void CheckParameters() override;
    virtual void Initialise() override;
    virtual void SetOptimiser() override;
    virtual double GetObjectiveFunctionValue() override;
    virtual void GetObjectiveFunctionGradient() override;
    virtual void GetApproximatedGradient() override;
    virtual float NormaliseGradient() override;
    virtual void UpdateParameters(float) override;
    virtual void CorrectTransformation() override;

  public:
    reg_f3d_ssm(int refTimePoints, int floTimePoints, const ShapeModel& shapeModel);

    /// @brief Return the weight of each mode, in standard deviations
    const vector<float>& GetModeWeights() const { return modeWeights; }
};
