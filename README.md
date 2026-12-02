# Cat-Bond Fund Analysis

After putting publicly reported cat bond and private ILS fund returns on a comparable fee basis, do any funds deliver a real CAT/ILS exposure that survives financing and is not just equity, rates or CTA beta?

The analysis is in [`notebooks/analysis.ipynb`](notebooks/analysis.ipynb). It is the source of truth for the method and results; this README covers setup, data provenance, and license. The decision table is [`notebooks/tables/scorecard.csv`](notebooks/tables/scorecard.csv). This is research, not investment advice.

## Setup

Install [uv](https://docs.astral.sh/uv/), then:

```bash
uv sync
uv run nbstripout --install
git config filter.nbstripout.extrakeys metadata.kernelspec
```

Open [`notebooks/analysis.ipynb`](notebooks/analysis.ipynb) in Jupyter or VS Code, select the environment created by `uv sync`, and run all cells.

The last two commands install and configure the commit filter, which keeps execution metadata and untagged outputs out of the committed notebook.

## Data and sources

[`data/raw/`](data/raw) holds the collected source data. Running the notebook writes derived panels to [`data/processed/`](data/processed), figures to [`notebooks/figures/`](notebooks/figures), and tables to [`notebooks/tables/`](notebooks/tables). The raw CSVs include source URLs where available, for reference and verification. Their inclusion does not imply that any particular figure was obtained from that source.

## License and third-party rights

CC0 1.0 applies only to copyright and related rights, if any, that I hold in my own contributions to this repository, including my original charts, documentation, and any rights I hold in the selection or arrangement of the compilation. See [LICENSE](LICENSE).

This does not grant, waive, or claim ownership of rights belonging to third parties in source documents or data. Source links are provided for provenance; they do not mean that the underlying data are licensed under CC0. Any applicable third-party rights remain unaffected.
