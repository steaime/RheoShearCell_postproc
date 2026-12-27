# RheoDLS_postproc

## Tests

From the repository root, with numpy, scipy, pandas and matplotlib installed:

    python -m unittest discover -s tests -t .

`tests/fixtures/` holds `Config_Rheo.ini` and `expLog.txt` of a few real runs, with the list of
data files each run wrote; the tests recreate those files empty in a temporary folder.
`tests/fixtures_simulated/` holds the same for runs of the program on a simulated controller.
