// geom.slang - geometry library for Slang.
//
// This is the public umbrella module. Implementation files live under
// `geom/src/` and are included into this module so callers can keep using:
//
//     import geom;
//
// References:
//   iq distance functions:  https://iquilezles.org/articles/distfunctions2d/
//   hg_sdf (Mercury):       https://mercury.sexy/hg_sdf
//   redblobgames hexagons:  https://www.redblobgames.com/grids/hexagons/
//
// Conventions:
//   - SDF radius arguments are apothems (centre -> flat edge) unless named.
//   - Hex axial helpers: `size` is the circumradius (centre -> vertex).
//   - Functions taking a 2D point take it as the first parameter.

module geom;

__include "src/core.slang";
__include "src/sdf2.slang";
__include "src/sdf3.slang";
__include "src/quat_frames.slang";
__include "src/rendering.slang";
__include "src/brdf.slang";
__include "src/noise.slang";
__include "src/erosion.slang";
__include "src/color.slang";
__include "src/path.slang";
__include "src/grid_field.slang";
