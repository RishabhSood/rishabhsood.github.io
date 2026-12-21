# /// script
# dependencies = ["manim>=0.19,<0.23"]
# ///
import argparse
from pathlib import Path
from runpy import run_path
from manim import Scene, tempconfig

parser = argparse.ArgumentParser(description="Render one local Manim scene for the notes")
parser.add_argument("file", type=Path)
parser.add_argument("scene")
args = parser.parse_args()
if not args.scene.isidentifier() or not args.file.is_file():
    parser.error("Provide an existing Python file and a scene class name")

output = Path("assets") / "scenes" / f"{args.scene}.mp4"
output.parent.mkdir(parents=True, exist_ok=True)
scene = run_path(str(args.file))[args.scene]
if not issubclass(scene, Scene):
    parser.error("Expected a Manim Scene subclass")
with tempconfig({"quality": "medium_quality", "format": "mp4",
                 "output_file": str(output.resolve()), "write_to_movie": True}):
    scene().render()
if not output.is_file():
    raise RuntimeError(f"Missing rendered clip: {output}")
print(output)
