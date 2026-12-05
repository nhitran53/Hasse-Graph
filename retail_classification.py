
import os
from collections import Counter
from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = int(os.environ.get("SEED", "42"))
DATA_FILE = os.environ.get("DATA_FILE", "data/Online Retail.xlsx")
rng = np.random.default_rng(SEED)
print("Random seed:", SEED)

#read invoices and keep valid purchases with exactly five distinct products
data = pd.read_excel(DATA_FILE)
data = data.dropna(subset=["InvoiceNo", "StockCode"]).copy()
data["InvoiceNo"] = data["InvoiceNo"].astype(str)
data["StockCode"] = data["StockCode"].astype(str)
data = data[~data["InvoiceNo"].str.upper().str.startswith("C")]
data = data[(data["Quantity"] > 0) & (data["UnitPrice"] > 0)]

baskets = {}
for invoice, group in data.groupby("InvoiceNo"):
    products = tuple(sorted(set(group["StockCode"])))
    if len(products) == 5:
        baskets[invoice] = products

invoice_ids = list(baskets)
rng.shuffle(invoice_ids)
original = {invoice: baskets[invoice] for invoice in invoice_ids[:500]}

#hide one product per invoice, 
#keeping distinct four-product baskets
observed, hidden, seen = {}, {}, set()
for invoice, products in original.items():
    missing = rng.choice(products)
    remaining = tuple(p for p in products if p != missing)
    if remaining in seen:
        continue
    observed[invoice] = remaining
    hidden[invoice] = missing
    seen.add(remaining)

#hidden product must occur in some other observed basket to be predicted
#repeat because removing a basket can make another product disappear
while True:
    product_pool = {p for basket in observed.values() for p in basket}
    valid = [invoice for invoice in observed if hidden[invoice] in product_pool]
    if len(valid) == len(observed):
        break
    observed = {invoice: observed[invoice] for invoice in valid}
    hidden = {invoice: hidden[invoice] for invoice in valid}

assert len(observed) >= 30, "Too few usable invoices"
for invoice in observed:
    assert hidden[invoice] in original[invoice]
    assert hidden[invoice] not in observed[invoice]
    assert len(observed[invoice]) == 4

product_pool = {p for basket in observed.values() for p in basket}
print("Usable invoices:", len(observed))
print("Products in graph:", len(product_pool))

#build an undirected graph so random walks can move between ranks.
# Products = rank 0, product pairs = rank 1, baskets = rank 2
H = nx.Graph()
for products in observed.values():
    for p in products:
        H.add_node(("product", p))
    for pair in combinations(products, 2):
        pair_node = ("pair", pair)
        for p in pair:
            H.add_edge(("product", p), pair_node)
        H.add_edge(pair_node, ("basket", products))

basket_nodes = [node for node in H if node[0] == "basket"]
print("Ordinary Hasse edges:", H.number_of_edges())


def make_augmented(overlap):
    """Connect baskets that share enough products."""
    graph = H.copy()

    for a, b in combinations(basket_nodes, 2):
        shared = set(a[1]) & set(b[1])

        if len(shared) >= overlap:
            graph.add_edge(a, b)

    return graph
basket_nodes = [node for node in H if node[0] == "basket"]
print("Basket nodes:", len(basket_nodes))

# create one hidden purchase (1) and one unpurchased product (0) per basket
examples = []
for invoice in observed:
    positive = hidden[invoice]
    negatives = sorted(product_pool - set(original[invoice]))
    if not negatives:
        continue
    negative = rng.choice(negatives)
    examples.extend([(invoice, positive, 1), (invoice, negative, 0)])

for invoice, product, label in examples:
    if label == 1:
        assert product == hidden[invoice] and product not in observed[invoice]
    else:
        assert product not in original[invoice]

#Keep both examples of each invoice in the same train/validation/test split
ids = sorted({invoice for invoice, _, _ in examples})
train_val_ids, test_ids = train_test_split(ids, test_size=0.20, random_state=SEED)
train_ids, val_ids = train_test_split(train_val_ids, test_size=0.25, random_state=SEED)
train_ids, val_ids, test_ids = set(train_ids), set(val_ids), set(test_ids)
assert not (train_ids & val_ids or train_ids & test_ids or val_ids & test_ids)
assert train_ids | val_ids | test_ids == set(ids)
print("Training / validation / testing invoices:", len(train_ids), len(val_ids), len(test_ids))

labels = np.array([label for _, _, label in examples])
train = np.array([invoice in train_ids for invoice, _, _ in examples])
validation = np.array([invoice in val_ids for invoice, _, _ in examples])
test = np.array([invoice in test_ids for invoice, _, _ in examples])
popularity = Counter(p for basket in observed.values() for p in basket)


def get_features(graph):
    """For each candidate: 3-, 4-, 5-step walk probabilities and popularity."""
    nodes = list(graph.nodes())
    index = {node: i for i, node in enumerate(nodes)}
    adjacency = nx.to_scipy_sparse_array(graph, nodelist=nodes, format="csr", dtype=float)
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    degree[degree == 0] = 1
    P = csr_matrix(adjacency.multiply((1 / degree)[:, None]))

    walks = {}
    for invoice, basket in observed.items():
        probability = np.zeros(len(nodes))
        probability[index[("basket", basket)]] = 1
        scores = []
        for step in range(1, 6):
            probability = np.asarray(probability @ P).ravel()
            if step in (3, 4, 5):
                scores.append(probability.copy())
        walks[invoice] = scores

    features = []
    for invoice, product, _ in examples:
        product_index = index[("product", product)]
        scores = walks[invoice]
        features.append([
            scores[0][product_index], scores[1][product_index],
            scores[2][product_index], popularity[product] / len(observed)
        ])
    return np.array(features)


def train_model(X, mask):
    """Use the same classifier for all representations."""
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(X[mask], labels[mask])
    return model
#choose the overlap threshold using validation data only
X_hasse = get_features(H)
X_popularity = X_hasse[:, 3:4]
best_overlap, best_score, best_features = None, -1, None

for overlap in (1, 2, 3):
    graph = make_augmented(overlap)
    X = get_features(graph)
    probabilities = train_model(X, train).predict_proba(X[validation])[:, 1]
    auc = roc_auc_score(labels[validation], probabilities)
    ap = average_precision_score(labels[validation], probabilities)
    print(f"Overlap {overlap}: +{graph.number_of_edges() - H.number_of_edges()} edges, "
          f"validation ROC AUC {auc:.3f}, AP {ap:.3f}")
    if auc > best_score:
        best_overlap, best_score, best_features = overlap, auc, X

print("Selected overlap threshold:", best_overlap)


#retrain with training + validation invoices; test only at the end.
def evaluate(name, X):
    probabilities = train_model(X, train | validation).predict_proba(X[test])[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    print(f"\n{name}")
    print("Test ROC AUC:", round(roc_auc_score(labels[test], probabilities), 3))
    print("Test average precision:", round(average_precision_score(labels[test], probabilities), 3))
    print("Test confusion matrix:\n", confusion_matrix(labels[test], predictions))


evaluate("Popularity baseline", X_popularity)
evaluate("Ordinary Hasse", X_hasse)
evaluate(f"Augmented Hasse, overlap {best_overlap}", best_features)