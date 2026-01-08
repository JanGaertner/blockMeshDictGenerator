# OpenFOAM blockMesh Generator (Python)

This repository provides a lightweight Python framework for **programmatically generating OpenFOAM `blockMeshDict` files**.  
It is designed for parametric, reproducible mesh generation of **pipes, cylinders, O-grids, and general hexahedral blocks**.

---

## Features

- Object-oriented representation of OpenFOAM geometry
- Supports:
  - Cylindrical sector blocks with curved (`arc`) edges
  - Cartesian boxes
  - General hexahedral blocks
- Automatic:
  - Point merging
  - Internal face detection
  - Edge deduplication
- Boundary patch assignment via geometric selection
- Export to valid `blockMeshDict`
- Interactive 3D mesh visualization in Jupyter notebooks

---

## Requirements

- Python ≥ 3.9
- NumPy
- Matplotlib (for visualization)
- *(Optional)* `ipympl` for interactive 3D plots

```bash
pip install numpy matplotlib ipympl
```

## Basic Usage
```python
from geometry import Point, createPipeBlock, visualize_blocks

blocks = []

createPipeBlock(
    origin=Point(0, 0, 0),
    axis="z",
    length=10.0,
    r1=1.0,
    r2=1.0,
    blocks=blocks,
    radial_cell_size=0.1,
    num_axial_cells=50,
)

visualize_blocks(blocks)
```


## Writing blockMeshDict

```python
points = []
mergeBlocks(blocks, points)
edges = mergeEdges(blocks)

boundary_ids = IdSet()
setBoundary(boundary_ids, blocks, points, "inlet", box=(p1, p2))

writeBlockMeshFile(
    points,
    blocks,
    edges,
    boundary_ids,
    filePath="./system",
    scale=1.0,
)
```

## License
MIT License

Copyright (c) Jan Wilhelm Gärtner

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

