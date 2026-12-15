# Third-party material

## GenieSim assets (AgiBot World): CC BY-NC-SA 4.0

The coke can and the apple come from the GenieSim asset library, Hugging Face dataset `agibot-world/GenieSimAssets`
(https://huggingface.co/datasets/agibot-world/GenieSimAssets, assets `real_cola_can_v2` and the apple). They are licensed
under **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International** (CC BY-NC-SA 4.0,
https://creativecommons.org/licenses/by-nc-sa/4.0/). © AgiBot World / the GenieSim authors.

Changes we made: converted the USD meshes to OBJ, removed the USD transform and re-centred them (bottom centre at the
origin, no scaling), re-made the materials for Blender/glTF (the originals are Omniverse MDL), and computed convex
collision hulls from the meshes.

These files, and the adaptations of them, stay under CC BY-NC-SA 4.0: **non-commercial use only**, with attribution,
and anything derived from them must be shared under the same licence. Our other licence terms do not apply to them.

- `openyam_mujoco/blender_assets/meshes/genie_cola_{label_vis,shell_vis,col_hull}.obj`, `genie_apple_{vis,col_hull}.obj`
- `openyam_mujoco/blender_assets/textures/genie_cola_label_basecolor.png`, `genie_apple_{basecolor,normal}.png`
- `objects/coke_can_1/` (render model, collision hull and texture of the can)
- in `scenes/*.xml`, the inline meshes `genie_cola_hull` and `genie_apple_hull`
- the same files inside the docker image (`/data/ziqiao/openyam_mujoco/blender_assets/`)

## Trademarks

The coke can label shows the Coca-Cola trademark. The green tea bottle label is a drawn approximation of the Ito En
"Oi Ocha" label. These brands belong to their owners and are used here only to resemble the real objects used on the
robot.

## Software in the docker image

The image contains Ubuntu 24.04 packages, Blender 4.2.3 (GPL), MuJoCo 4.0.1 (Apache 2.0) and the Python packages
listed in `requirements.txt`, each under its own licence.
