# Iris dataset

Fisher, R. A. (1936). Iris [Dataset]. UCI Machine Learning Repository.
[DOI 10.24432/C56C76](https://doi.org/10.24432/C56C76).

The [UCI distribution](https://archive.ics.uci.edu/dataset/53/iris) makes this dataset
available under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
The repository license applies to the code. The dataset retains its CC BY 4.0 license.

The source file is `bezdekIris.data` from
[iris.zip](https://archive.ics.uci.edu/static/public/53/iris.zip).
Its original SHA-256 is `0fed2a99db77ec533a62dc66894d3ec6df3b58b6a8f3cf4a6b47e4086b7f97dc`.
We renamed it to `iris.csv` and normalized the trailing newline.
All 150 records and their order are preserved. The loader maps the species to 0,
1 and 2 in setosa, versicolor and virginica order.
