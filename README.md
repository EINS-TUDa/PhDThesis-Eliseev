# Supplementary materials for the PhD thesis by Andrei (Andrew) Eliseev

<div align="center">

| Thesis (link to the file will appear after the official publication) |
|:------------------:|

</div>

This repository contains data and source code to custom programs used in the PhD thesis _Theoretical insights into optimisation problems related to the resilience of electrical distribution grids_ by Andrei (Andrew) Eliseev.
The repository is structured as follows:

```text
Chapter 3
  ├ Dataset
  │   └ ...
  ├ Program used to compute treewidth
  │   └ ...
  └ Process grid.py
Chapter 4
  └ Theorem 4.24.ipynb
```

## Chapter 3/Dataset

This folder contains the dataset with the physical topologies of 20 MV distribution grids from major French cities.
Each city has a dedicated subfolder, each of which contains five corresponding files:
* Grid geospatial.obj
* Grid GCC geospatial.obj
* Grid GCC physical topology.gr
* Grid GCC physical topology.obj
* Grid GCC DG-kernel.gr
* Grid GCC DG-kernel.obj

See Sections 3.2.1 and 3.2.2 of the thesis for more information about the contents of these files.

## Chapter 3/Program used to compute treewidth

This folder contains the source code for the program written to compute the treewidth of distribution grids.
In order to compile it, you will need to install the Rust compiler and Cargo, version ≥ 1.97.1.
Run `cargo build --release` inside the folder to compile the tool.
Usage instructions can be found in Subsection 3.2.3 of the thesis.

## Chapter 3/Process grid.py

This is the Python script that was used inside Blender to process the geospatial data describing French distribution grids.
See the comments inside the file and Subsection 3.2.2 of the thesis for more information.

## Chapter 4/Theorem 4.24.ipynb

This file contains the proof of Theorem 4.24 from the thesis.
