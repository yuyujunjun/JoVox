import argparse
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from voxelgen.generate import img2mesh
from voxelgen.generate.generator import get_spec, spec_from_dir


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Image -> 64^3 voxel structure -> mesh (TRELLIS.2 second stage).")
    ap.add_argument("--stage", required=True, choices=["prep", "voxel", "mesh"],
                    help="prep: remove the background and center the object; voxel: generate the structure; "
                         "mesh: turn the structure into a mesh")
    ap.add_argument("--in_dir", help="prep: folder of input images (.png, .jpg, .jpeg, .webp)")
    ap.add_argument("--out", required=True, help="output folder; each stage reads the results of the previous one from it")
    ap.add_argument("--seed", type=int, default=0, help="voxel and mesh: random seed")
    ap.add_argument("--model", help="prep, voxel: folder of a downloaded model (model.safetensors and config.yaml)")
    ap.add_argument("--spec", help="prep, voxel: voxelgen64_trained (a checkpoint of your own training), instead of --model")
    ap.add_argument("--step", type=int, default=None, help="prep, voxel: checkpoint step, only with --spec voxelgen64_trained")
    ap.add_argument("--batch", type=int, default=1, help="voxel: images per sampling call")
    a = ap.parse_args()
    if a.stage in ("prep", "voxel"):
        assert (a.model is None) != (a.spec is None), f"--stage {a.stage} requires either --model or --spec"
        spec = spec_from_dir(a.model) if a.model else get_spec(a.spec, a.step)
    if a.stage == "prep":
        assert a.in_dir, "--stage prep requires --in_dir"
        img2mesh.prep(a.in_dir, a.out, spec)
    elif a.stage == "voxel":
        img2mesh.voxel(a.out, spec, a.seed, a.batch)
    else:
        img2mesh.mesh(a.out, a.seed)
    print(f"=== IMG2MESH {a.stage} DONE", flush=True)
