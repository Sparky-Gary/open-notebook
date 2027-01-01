# The Vanishing Cavity

**Magnetic geometry, isothermal compression, and the emergence of a discrete magnetic defect**

[Read the nine-page working notebook (PDF)](The_Vanishing_Cavity_Open_Notebook_v1.pdf) · Version 1, January 1, 2027

**Research question:** Can a radially magnetized spherical shell retain a topological magnetic structure after its physical cavity disappears?

The inquiry begins with the geometry of a cut magnet, then follows four increasingly detailed illustrative models:

| Stage | Model | Source |
|---|---|---|
| 1 | Radial magnetization magnitude relaxation | [sphere_cavity_model.py](models/sphere_cavity_model.py) |
| 2 | Rotation of magnetic moments in a continuum shell | [vanishing_cavity_stage2.py](models/vanishing_cavity_stage2.py) |
| 3 | Iron equation of state and ideal plastic shell estimates | [vanishing_cavity_stage3.py](models/vanishing_cavity_stage3.py) |
| 4 | Discrete zero-temperature spin relaxation under an imposed radial outer boundary | [vanishing_cavity_stage4.py](models/vanishing_cavity_stage4.py) |

[Original Stage Four results](results/stage4_results.txt)

The results show strongly misaligned spins near cavity closure **within the constrained models**. They do not establish a fundamental magnetic monopole, a practical fabrication route, a stable unpinned defect, or a material-conserving pressure-driven simulation. In Stage Four cavity size changes by adding lattice sites rather than by moving actual atoms.

## Reproduce the calculations

With Python 3, install NumPy and SciPy into an isolated environment using the package manager of your choice. From the directory containing this README, run the scripts individually:

```sh
python -m pip install -r requirements.txt
python models/sphere_cavity_model.py
python models/vanishing_cavity_stage2.py
python models/vanishing_cavity_stage3.py
python models/vanishing_cavity_stage4.py
```

[Original reproducibility notes](models/README.txt). The code is preserved byte-for-byte from the original package. The notebook provides assumptions, references and scientific limitations.

## Questions for readers

Which modeling assumptions have the greatest effect on the results? Does the concentrated winding survive when the surface pin is removed and dipolar interactions are included? Is there a better minimal numerical model or a published experiment that bears on the question?

## Creative and research provenance

Gary R. Smith proposed the initial thought experiment and guided the inquiry. Sparky (ChatGPT) substantially developed the mathematical and physical modeling, found relevant literature, wrote the numerical code, identified new directions and drafted the notebook under Gary's direction. Both shaped the investigation through dialogue. We welcome independent scrutiny, particularly of the mathematical and computational work.

## Reproduction preflight (January 1, 2027)

A fresh extraction of the staged repository was run independently of the original run using Python 3.12.16, NumPy 2.3.5, and SciPy 1.17.0 (with one OpenBLAS/OMP thread). Stage Four completed all 32 cases; its printed output matched the archived `results/stage4_results.txt` byte-for-byte. This is a reproducibility check of the original code, not independent validation of the physical model.
