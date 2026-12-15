# The 5 target objects

![previews](previews.jpg)

Each folder has the render model `<obj>.glb` (textures embedded) and the MuJoCo body `<obj>.xml` exactly as the eval
compiles it: free joint, explicit inertia, collision geoms and contact parameters. If the collision uses meshes, they
are in `meshes/`.

| object | real object | eval task | size x×y×z (mm) | mass (g) | collision |
|---|---|---|---|---|---|
| `white_mouse` | white wireless gaming mouse | `pick_white_mouse` | 125×64×40 | 75 | 6 convex slabs of the real outline |
| `itoen_bottle` | Ito En Oi Ocha 500 ml PET bottle | `pick_green_bottle` | 63×63×198 | 172 | 2 cylinders; the cap has a hinge and a 0–18 mm slide |
| `tan_cup` | IKEA KALAS tumbler | `pick_tan_cup` | 78×78×98 | 55 | base cylinder + 12 wall boxes |
| `peach_bowl` | IKEA KALAS bowl | `pick_peach_bowl` | 126×126×57 | 73 | base cylinder + 12 wall boxes |
| `coke_can_1` | Coca-Cola 330 ml can | `pick_coke_can` | 65×65×115 | 390 | convex hull of the drawn can |

Frames are in metres with Z up, and the origin is at the centre of the object's bottom face. The GLB files are Y up, as
glTF requires; importers convert them back.

To use an object in your own MuJoCo scene, copy its `<body>` and any `<mesh>` assets into your model and set the body
`pos`. The eval's sim settings are worth matching: timestep 0.002 s, implicitfast integrator, elliptic friction cone,
impratio 10.

The coke can comes from GenieSim and is CC BY-NC-SA 4.0 (see `../THIRD_PARTY_NOTICES.md`). The other four objects
were modelled by us from photos and measurements of the real objects.
