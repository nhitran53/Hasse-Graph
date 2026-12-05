
# Hasse Graph Representations for Topological Deep Learning

This project explores how ordinary and augmented Hasse graphs represent higher-order relationships in shopping transaction data. It accompanies an undergraduate research survey titled *Everything Is Connected: A Survey of Hasse Graph Representations for Topological Deep Learning*.

## Project Overview

Traditional graphs represent relationships between pairs of objects. However, many real-world interactions involve groups of objects, such as several products purchased in the same transaction.

Combinatorial complexes provide a way to represent these groups at different ranks:

- **Rank 0:** Individual products
- **Rank 1:** Product pairs
- **Rank 2:** Complete shopping baskets

An ordinary Hasse graph connects cells through containment relationships. An augmented Hasse graph preserves these connections and adds selected neighborhood relationships between cells.

This project investigates whether adding connections between shopping baskets that share products can improve missing-product prediction.

## Research Paper

**Everything Is Connected: A Survey of Hasse Graph
Representations for Topological Deep Learning**

Read the full paper:

[View the Research Paper (PDF)]([Hasse_Graph_Survey.pdf](https://github.com/nhitran53/Hasse-Graph/blob/main/Hasse_Graph%20(1).pdf))

## Dataset

The project uses the [UCI Online Retail dataset](https://archive.ics.uci.edu/dataset/352/online+retail), which contains transactions from a UK-based online retailer.

The data is cleaned by removing records with missing identifiers, canceled invoices, and nonpositive quantities or prices.

The classification experiment samples invoices containing exactly five distinct products. One product is hidden from each selected transaction, and the remaining four products are used to construct the graph.

The original dataset is not included in this repository.

## Methodology

1. Clean and group retail records into shopping baskets.
2. Represent products, pairs, and baskets as ranked cells.
3. Construct an ordinary Hasse graph from containment relationships.
4. Add connections between baskets that share at least 1, 2, or 3 products.
5. Calculate random-walk probabilities after 3, 4, and 5 steps.
6. Use these probabilities and product popularity as features for logistic regression.
7. Select the augmentation rule using validation ROC AUC.
8. Compare the models on a held-out test set.

The experiment uses a 60% training, 20% validation, and 20% testing split by invoice and is repeated across five random seeds.

For random-walk calculations, graph connections are treated as undirected.

## Results

| Random Seed | Selected Overlap | Ordinary Hasse ROC AUC | Augmented Hasse ROC AUC |
|---|---|---|---|
| 101 | 1 | 0.791 | 0.806 |
| 102 | 1 | 0.752 | 0.782 |
| 103 | 1 | 0.791 | 0.810 |
| 104 | 1 | 0.750 | 0.767 |
| 105 | 2 | 0.776 | 0.775 |
| **Mean** | — | **0.772** | **0.788** |

The augmented representation achieved higher ROC AUC in four of five runs. Mean average precision also increased from **0.795 to 0.822**.

These findings provide preliminary evidence that selected neighborhood connections can improve missing-product prediction. The improvements are modest, and the results do not establish that augmentation is always beneficial.

### ROC AUC Comparison

![ROC AUC comparison](retail_auc_comparison.png)

### Hasse Graph Visualization

![Ordinary and augmented Hasse graphs](retail_hasse_comparison.png)

## Project Files

| File | Description |
|---|---|
| `retail.py` | Constructs a combinatorial complex and visualizes ordinary and augmented Hasse graphs |
| `retail_classification.py` | Runs the missing-product prediction experiment |
| `retail_results_plot.py` | Creates the ROC AUC comparison figure |

## How to Run

Clone this repository:

```bash
git clone https://github.com/nhitran53/Hasse-Graph.git
cd Hasse-Graph
```

Install the required Python packages:

```bash
python -m pip install pandas networkx numpy scipy scikit-learn matplotlib toponetx openpyxl
```

Download the **Online Retail** dataset from the UCI Machine Learning Repository and save it as:

```text
data/Online Retail.xlsx
```

Run the graph visualization:

```bash
python retail.py
```

Run the classification experiment for one random seed:

```bash
SEED=101 python retail_classification.py
```

To reproduce all five runs on macOS or Linux:

```bash
for seed in 101 102 103 104 105; do
    SEED=$seed python retail_classification.py
done
```

Generate the ROC AUC comparison figure:

```bash
python retail_results_plot.py
```

## Limitations

This is an initial research experiment using sampled retail transactions. Some invoices are excluded when their hidden product cannot be represented in the observed graph.

Negative examples are randomly selected, and the observed portions of test baskets are included in graph construction. The experiment therefore evaluates a transductive missing-product prediction setting rather than a fully unseen-transaction setting.

The prediction method uses random-walk features and logistic regression; it does not train a graph neural network.

## Technologies

Python, pandas, NetworkX, TopoNetX, NumPy, SciPy, scikit-learn, and Matplotlib.

## Dataset Reference

Chen, D. (2015). *Online Retail*. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33

## References

1. Bick, C., Gross, E., Harrington, H. A., & Schaub, M. T. (2023).
   *What Are Higher-Order Networks?*
   SIAM Review, 65(3), 686–731.
   https://doi.org/10.1137/21M1414024

2. Hajij, M., et al. (2022).
   *Topological Deep Learning: Going Beyond Graph Data.*
   arXiv:2206.00606.
   https://arxiv.org/abs/2206.00606

3. Hajij, M., et al. (2023).
   *Combinatorial Complexes: Bridging the Gap Between Cell Complexes and Hypergraphs.*
   57th Asilomar Conference on Signals, Systems, and Computers.
   https://doi.org/10.1109/IEEECONF59524.2023.10477018

4. Frantzen, F., et al. (2026).
   *TopoEmbedX: A General Framework for Representation Learning on Topological Domains.*
   arXiv:2609.37884.
   https://arxiv.org/abs/2609.37884

5. Chen, D. (2015).
   *Online Retail.*
   UCI Machine Learning Repository.
   https://doi.org/10.24432/C5BW33
