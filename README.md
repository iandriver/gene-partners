# Gene partners

Search one AnnData object for genes associated with a seed or a panel of seeds. Explore the [worked Kang notebook](examples/kang.ipynb). To rerun it, prepare the example input as described below. Install from this directory with `pip install .` or `pip install '.[grn]'` for GRNBoost2.

```python
from gene_partners import gene_partners
hits = gene_partners(adata, ["SLC11A1", "VIM"], groupby="condition")
```

Pass identifiers from adata.var_names. The optional layer selects the expression matrix. The default uses X. Pearson reads row blocks, shares each block across seeds, and keeps per-group summaries. Memory grows with genes × seeds × groups. Results include r, cell count and fraction nonzero. Undefined correlations appear as NaN. Cells with missing group labels are excluded. After an outer concat, verify that the selected genes were assayed across the cells included in the search.

* bigsur_partners computes BigSur modified corrected Pearson coefficients from raw counts for one seed. Supply the biological CV explicitly and retain the full assay to preserve library sizes. The implementation evaluates the upstream coefficient formula in blocks. P-values and CV fitting are outside this release.
* paired_change computes treated minus control Pearson r for each matched donor and reports the median change and number of defined pairs. This descriptive summary weights donors equally.
* grnboost_targets runs Arboreto’s GRNBoost2 regression and feature-importance calculation on the supplied TF and target panels. It materializes these panels, fits one target at a time, and omits self-predictors. Set random_state for repeatability. Importance describes the fitted model.

## Reproduce

Install the test extras with `pip install '.[test]'` and run `python -m pytest tests`. Tests compare multi-seed output with NumPy, paired changes with donor-specific dense calculations, corrected scores with BigSur 0.0.8, and TF importance with Arboreto 0.1.6. The earlier 500k-cell benchmark covered the single-seed prototype. This release has functional validation on panels and real paired data.

To build the example H5AD, download GSE96583_RAW.tar, GSE96583_batch2.genes.tsv.gz and GSE96583_batch2.total.tsne.df.tsv.gz from the GEO series and run `python examples/prepare_kang.py DOWNLOAD_DIRECTORY examples/kang.h5ad`. Full-library normalization and original counts are retained. The example uses GSM2560248 and GSM2560249 and filters to CD14 monocyte singlets.

[Dataset](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96583) · [BigSur](https://pmc.ncbi.nlm.nih.gov/articles/PMC11411778/) · [Arboreto](https://github.com/aertslab/arboreto)

## Plotting

Install with `pip install '.[plot,grn]'` and import `from gene_partners import pl`. After generating the gallery, open examples/gallery/index.html for all nine views. The interactive network HTML includes the plot library and expression-pair images for offline use.

Run `python examples/gallery.py` to regenerate the gallery from the adjacent Kang H5AD. The script contains each plotting call. Static functions return Matplotlib figures. The neighborhood function returns standalone HTML for one or two incoming TF hops. Supply a stability column to regulators() when bootstrap selection frequencies are available. Evidence columns accept missing values. Module functions accept user-supplied gene lists and materialize only those expression columns. The module-change view compares within-condition correlations and mean expression descriptively across all selected cells.

## Networks with arbitrary predictor genes

Use `predictive_network(adata, predictors=[...], targets=[...], random_state=17)` to fit an unsigned predictor-importance network with GRNBoost2. Gene identifiers may overlap between the two lists. Each target is omitted from its own predictors. For comparisons across conditions, fit each condition separately and use a consistent candidate list. A directed edge records which gene predicted which response. Shared cell state and sequencing depth can produce predictive edges.

Run examples/non_tf_network.py to reproduce the Kang demonstration. It compares six TFs, six non-TFs and their union for three target genes in control and stimulated monocytes. Each held-out donor's score compares the model's squared prediction error with a constant prediction from the other seven donors. The CSV files contain scores by donor, full-data edges, and within-fold importance ranks. Candidate genes were selected for illustration following exploration of these cohorts.

### Can several genes predict a target better than one?

```python
from gene_partners import predict_targets

result = predict_targets(
    adata,
    predictors=["VIM", "LYZ", "VCAN"],
    targets="SLC11A1",
    holdout="donor",       # column in adata.obs
    groupby="condition",   # optional, fit each condition separately
    models=["linear", "ridge"],
    drop=["VIM"],
)
print(result.summary)
print(result.ablations)
```

![Eight held-out donor scores for SLC11A1 and ISG15](docs/figures/donor-prediction.png)

Each dot represents one held-out donor in the Kang control CD14 monocytes. Diamonds
show the median across eight donors. The 12-gene linear model gained 0.029 R² over
the best single gene for ISG15 and 0.0005 for SLC11A1. For both targets, some
donors did better with one gene. The smaller panel above illustrates the API.
[Run the 12-gene example](examples/predict_kang.py).

Each fold holds out one donor. The best single gene is chosen by absolute Pearson
correlation on the training donors, then fit by linear regression. Both the panel
and the single gene predict the same held-out cells. Predictive R² compares their
squared errors with predicting the training mean. Negative values mean the training
mean did better. The summary reports the median of the paired gains across donors.
A positive `loss_r2` means predictions got worse when that gene was removed and the
model refit. Genes with similar expression can substitute for one another.
These scores measure predictive value and cannot establish regulation.

Use `layer=` to select expression values. The selected panel is loaded into memory.
Choose predictors in advance or independently of the evaluation donors. If upstream
preprocessing learned features across donors, the scores can be optimistic.
Install the `boost` extra for XGBoost and GRNBoost2. See
[the Kang example](examples/predict_kang.py) and its
[donor-level scores](examples/non-tf-results/prediction-scores.csv).

## Does the correlation hold within a cell type or donor?

![Pearson correlations by cell type in PBMC3k and by donor in Hao](docs/figures/other-datasets.png)

In Scanpy's PBMC3k example, CD3D and CD3E correlate at 0.515 across all 2,638
cells. Within the annotated CD4 and CD8 T cells, the correlations are 0.139
and 0.119. Pooling cell types answers a different question from asking how
two genes vary among cells of the same type. Some groups here are small,
including just 15 megakaryocytes.

In Hao's day-zero CD14 monocytes, SLC11A1 and VIM have a positive correlation
in each of eight donors. The correlations are modest (0.016 to 0.131).
This pair was chosen after exploring the cohorts.

To reproduce, install the plot extra and download the
[processed PBMC3k file](https://exampledata.scverse.org/scanpy/pbmc3k.h5ad).
Place the [Hao 5′ metadata](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE164nnn/GSE164378/suppl/)
and the [GSM5008740 RNA matrix, features and barcodes](https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM5008nnn/GSM5008740/suppl/)
in one directory. Run the example from the repository root:

```sh
python examples/other_datasets.py pbmc3k.h5ad path/to/hao
```

The script uses the expression stored in PBMC3k's `.raw.X`. For Hao it scales
each cell to 10,000 total RNA counts and applies log1p before calculating
correlations. It prints the number of cells behind each point.
