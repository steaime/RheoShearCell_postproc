# Example data

`09A_trimmed/` holds the rheology files of one run of the 2D shear cell, used by
`Tutorial_2DShearCell.ipynb` (open the notebook from this folder).

- Sample: 4% carbopol suspension, gap 0.3 mm, surface 5.9 cm² (run 09A_Amp0.20, November 2026,
  with F. Blanc and P. Edera).
- Protocol: linear oscillations along X and Y, preshear along Y, decreasing strain sweep along Y
  (21 amplitudes), relaxation at zero force, linear test, oscillation at 20% strain along Y, final linear test.
- Light scattering files are not included.

Changes from the original run, to keep the folder under 2 MB:
- each data file keeps one row every N (N between 1 and 16, chosen per file), so the sampling interval
  is 3 to 90 ms instead of 1 to 40 ms; the header and the original row numbers are kept;
- the main oscillation `08_Oscill` is cut to its first 40 s (20 periods) instead of 400 s, and its duration
  is changed to 40 s in `Config_Rheo.ini`, in the header of `expLog.txt` and in its row of the expLog table
  (`Duration`, `EndedOn`, `Time`).
