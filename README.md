<img src="https://github.com/KCL-BMEIS/niftyreg/blob/master/logo/nifty_reg_logo.png?raw=true" alt="NiftyReg logo" title="NiftyReg" height="80">

# NiftyReg

[![License](https://img.shields.io/github/license/KCL-BMEIS/NiftyReg)](https://github.com/KCL-BMEIS/niftyreg/blob/master/LICENSE.txt)
[![Coverage Status](https://codecov.io/gh/KCL-BMEIS/niftyreg/branch/master/graph/badge.svg)](https://codecov.io/gh/KCL-BMEIS/niftyreg/tree/master)
[![Static Code Analysis](https://github.com/KCL-BMEIS/niftyreg/actions/workflows/analysis.yml/badge.svg)](https://github.com/KCL-BMEIS/niftyreg/actions/workflows/analysis.yml)
[![Tests](https://github.com/KCL-BMEIS/niftyreg/actions/workflows/tests.yml/badge.svg)](https://github.com/KCL-BMEIS/niftyreg/actions/workflows/tests.yml)



### WHAT DOES THE PACKAGE CONTAIN?

The code contains programs to perform rigid, affine and non-linear registration
of 2D and 3D images stored as Nifti or Analyze (nii or hdr/img).

The rigid and affine registration are performed using an algorithm initially
presented by Ourselin et al.[1]. The symmetric versions of the rigid and
affine registration have been presented in Modat et al.[2].
The non-linear registration is based on the work is based on the work initially
presented by Rueckert et al.[3]. The current implementation has been presented
in Modat et al.[4].

Ourselin et al.[1] presented an algorithm called Aladin, which is based on
a block-matching approach and a Trimmed Least Square (TLS) scheme. Firstly,
the block matching provides a set of corresponding points between a reference
and a warped floating image. Secondly, using this set of corresponding points,
the best rigid or affine transformation is evaluated. This two-step loop is
repeated until convergence to the best transformation.
In our implementation, we used the normalised cross-correlation between the
reference and warped floating blocks to extract the best correspondence. The
block width is constant and has been set to 4 pixels or voxels. A coarse-to-
ﬁne approach is used, where the registration is ﬁrst performed on down-sampled
images (using a Gaussian pyramid) and finally performed on full resolution
images. The symmetric approach optimises concurrently forward and backward
transformations.
reg aladin is the name of the command to perform rigid or affine registration.

The non-rigid algorithm implementation is based on the Free-From Deformation
presented by Rueckert et al.[3]. However, the algorithm has been re-factored
in order to speed-up registration. The deformation of the floating image is
performed using cubic B-splines to generate the deformation ﬁeld. Concretely,
a lattice of equally spaced control points is defined over the reference image
and moving each point allows to locally modify the mapping to the floating
image. In order to assess the quality of the warping between both input images,
an objective function composed from the Normalised Mutual Information (NMI) and
the Bending-Energy (BE) is used. The objective function value is optimised
using the analytical derivative of both, the NMI and the BE within a conjugate
gradient scheme. The symmetric version of the algorithm takes advantage of
stationary velocity field parametrisation.
reg f3d is the command to perform non-linear registration.

A third program, called reg resample, is been embedded in the package. It
uses the output of reg aladin and reg f3d to apply transformation, generate
deformation ﬁelds or Jacobian map images for example.

A set of control point grids that register one reference image to several training
images can be summarised by a statistical shape model, following the statistical
deformation models of Rueckert et al.[5]. It holds the mean grid and the main modes
of variation, from which new grids are generated.
reg ssm is the command to build a model and to generate a grid from it.
With a model, reg f3d optimises the weights of the modes instead of the position of
every control point, so that the transformation stays within the model. The control
points can also be optimised at the last level, with a penalty on their distance to the
model.

The code has been implemented for CPU and GPU architecture. The former
code is based on the C/C++ language, whereas the later is based on CUDA
(http://www.nvidia.com).

The nifti library (http://nifti.nimh.nih.gov/) is used to read and write
images. The code is thus dealing with nifti and analyse formats.

If you are planning to use any of our research, we would be grateful if you
would be kind enough to cite reference(s) 2 (rigid or affine) and/or
4 (non-rigid).

### HOW TO REGISTER WITH A SHAPE MODEL?

1. Register one reference image to each training image. The reference and the control
point spacing have to be the same for all of them, and -vel is not supported.
```
reg_aladin -ref reference.nii -flo train1.nii -rigOnly -aff train1.txt
reg_f3d -ref reference.nii -flo train1.nii -aff train1.txt -cpp train1_cpp.nii
```

2. Build the model. The mask selects the structure of interest in the reference image.
The rigid pose of each grid is removed, so that differences in size are part of the model.
The registration time grows with the number of modes, which -modes limits.
```
reg_ssm -train train1_cpp.nii train2_cpp.nii train3_cpp.nii -rmask mask.nii -out model.nii
```

3. Generate the shape at chosen weights to look at a mode, here two standard deviations
along the first one. The output is a control point grid, as from reg_f3d.
```
reg_ssm -model model.nii -w 2 -out mode1_cpp.nii
```

4. Register a new image. Its pose comes from a rigid registration, and -ssmout writes the
weights of the modes. A mask that excludes the border of the images is recommended.
```
reg_aladin -ref reference.nii -flo new.nii -rigOnly -aff new.txt
reg_f3d -ref reference.nii -flo new.nii -rmask mask.nii -aff new.txt -ssm model.nii -ssmout weights.txt -cpp new_cpp.nii
```

By default the transformation stays within the model. A larger -ssmw keeps the weights of
the modes closer to the mean shape. With -ssmfree, the control points can also leave the
model at the last level; -ssmtol is the distance in mm that is typically accepted. Use at
least two levels, so that the constrained result is the starting point. Folding correction
(-jl), an input grid (-incpp) and restricted axes (-nox, -noy, -noz) can't be used with a
model.

### REFERENCES

[1] Ourselin, et al. (2001). Reconstructing a 3D structure from serial
histological sections. Image and Vision Computing, 19(1-2), 25–31.

[2] Modat, et al. (2014). Global image registration using a symmetric block-
matching approach. Journal of Medical Imaging, 1(2), 024003–024003.
doi:10.1117/1.JMI.1.2.024003

[3] Rueckert, et al.. (1999). Nonrigid registration using free-form
deformations: Application to breast MR images. IEEE Transactions on Medical
Imaging, 18(8), 712–721. doi:10.1109/42.796284

[4] Modat, et al. (2010). Fast free-form deformation using graphics processing
units. Computer Methods And Programs In Biomedicine,98(3), 278–284.
doi:10.1016/j.cmpb.2009.09.002

[5] Rueckert, et al. (2003). Automatic construction of 3-D statistical
deformation models of the brain using nonrigid registration. IEEE Transactions
on Medical Imaging, 22(8), 1014–1025. doi:10.1109/TMI.2003.815865
