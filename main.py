"""Hand in the judge sheet: copy keyframes.jpg to the output path and print it."""
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "keyframes.jpg")
OUT = os.path.join(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"), "entry.png")

shutil.copyfile(SRC, OUT)
print(OUT)
