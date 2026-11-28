
import pandas as pd
import networkx as nx
import toponetx as tnx
from itertools import combinations
import matplotlib.pyplot as plt
from collections import Counter

data = pd.read_excel("data/Online Retail.xlsx")

print("Original dataset shape:", data.shape)
print("\nColumn names:")
print(data.columns.tolist())

#remove rows without a product or invoice ID
#cleaning
#convert ids to strings
#remove canceled invoices and invalid purchases
data = data.dropna(subset=["InvoiceNo", "StockCode"])
data["InvoiceNo"] = data["InvoiceNo"].astype(str)
data["StockCode"] = data["StockCode"].astype(str)
data = data[~data["InvoiceNo"].str.upper().str.startswith("C")]
data = data[(data["Quantity"] > 0) & (data["UnitPrice"] > 0)]

print("\nRows after cleaning:", len(data))

# Each invoice contains a set of product codes.
baskets = {}
#combine products from same invoice to one shopping basket 
#baskets with 3 products and up can form rank-2 cell 
for invoice, group in data.groupby("InvoiceNo"):
    products = tuple(sorted(set(group["StockCode"])))
    if len(products) >= 3:
        baskets[invoice] = products

print("Invoices with at least 3 products:", len(baskets))

print("\nExample baskets:")
for invoice, products in list(baskets.items())[:3]:
    print(invoice, products[:10])

# Choose a small sample for graph construction.
'''sample = {}
seen_groups = set()
#no products in seen group and no baskets larger 7 smaller 3
for invoice, products in baskets.items():
    if not 3 <= len(products) <= 7:
        continue
    if products in seen_groups:
        continue

    sample[invoice] = products
    seen_groups.add(products)

    if len(sample) == 30:
        break

print("\nSelected invoices:", len(sample))'''
#use baskets containingn exactly 5 distinct products
#keep equal sizes avoid one basket containing another 
candidates = {invoice:products for invoice, products in baskets.items()
    if len(products)==5
    }
#count how many baskets contain each product pair
pair_counts=Counter()
for products in candidates.values():
    for pair in combinations(products,2):
        pair_counts[pair]+=1
common_pair, frequency = pair_counts.most_common(1)[0]
print("Selected shared pair:", common_pair)
print("Invoices containing this pair:", frequency)

sample = {}
seen_groups = set()
for invoice, products in candidates.items():
    # select baskets containing both products.
    if not set(common_pair).issubset(products):
        continue
    #avoid duplicate basket cells.
    if products in seen_groups:
        continue
    sample[invoice] = products
    seen_groups.add(products)
    if len(sample) == 30:
        break
print("Selected invoices:", len(sample))


# Construct the combinatorial complex.
cc = tnx.CombinatorialComplex()

for products in sample.values():
    #add rank 0 individual products
    for product in products:
        cc.add_node(product)
    #add rank 1 pairs of products
    for pair in combinations(products, 2):
        cc.add_cell(pair, rank=1)
    #add rank 2 shopping basket
    cc.add_cell(products, rank=2)
print("CC shape:", cc.shape)

#hasse graph
H = nx.DiGraph()
#product cells become nodes
for product in cc.skeleton(0):
    H.add_node(("product", tuple(sorted(product))), rank=0)
#product-pair cells become nodes
for pair in cc.skeleton(1):
    H.add_node(("pair", tuple(sorted(pair))), rank=1)
#basket cells become nodes
for face in cc.skeleton(2):
    H.add_node(("basket", tuple(sorted(face))), rank=2)
#add vertex pair cover relations
#creates directed ege from each product to every pair containing it 
for node in list(H.nodes()):
    if node[0] == "pair":
        pair = node[1]

        for product in pair:
            product_node = ("product", (product,))
            H.add_edge(product_node, node)
#add pair basket cover relations
for node in list(H.nodes()):
    if node[0] == "basket":
        basket = node[1]

        for pair in combinations(basket, 2):
            pair_node = ("pair", tuple(sorted(pair)))
            H.add_edge(pair_node, node)

print("Ordinary Hasse nodes:", H.number_of_nodes())
print("Ordinary Hasse edges:", H.number_of_edges())


#augmented hasse graph
AH = H.copy()
#want co-adjacency connections so we only use rank-2 baskets
basket_nodes = [node for node in H.nodes()
    if node[0] == "basket"]
#converting to sets makes it easy to check which products they have in common
#find share products 
#add co-adjacency edges if baskets share at least 2 products
#meaning they contain common rank-1 product-pair cell
#co-adjacent through rank 1
for basket1, basket2 in combinations(basket_nodes, 2):
    products1 = set(basket1[1])
    products2 = set(basket2[1])
    shared = products1.intersection(products2)
    if len(shared) >= 2:
        AH.add_edge(basket1, basket2)
        AH.add_edge(basket2, basket1)
#count new edges 
print("\nAugmented Hasse nodes:", AH.number_of_nodes())
print("Augmented Hasse edges:", AH.number_of_edges())
new_edges = [(u, v) for u, v in AH.edges()
    if not H.has_edge(u, v)]
print("New augmented edges:", len(new_edges))

#visualize both graphs
#calculate positions for nodes 
#assign colors for ranks
pos = nx.spring_layout(AH.to_undirected(), seed=42)
colors = {
    0: "lightblue",
    1: "lightgreen",
    2: "orange"
}
node_colors = [
    colors[H.nodes[node]["rank"]]
    for node in H.nodes()
]
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
#draw hasse graph
nx.draw_networkx(
    H, pos=pos, ax=axes[0],
    node_color=node_colors,
    node_size=30,
    with_labels=False,
    arrows=False,
    width=0.5
)
axes[0].set_title("Ordinary Hasse Graph")
#draw augmented graph
#edges in red 
nx.draw_networkx(
    H, pos=pos, ax=axes[1],
    node_color=node_colors,
    node_size=30,
    with_labels=False,
    arrows=False,
    width=0.5
)
nx.draw_networkx_edges(
    AH, pos=pos, edgelist=new_edges,
    ax=axes[1], edge_color="red",
    width=1.2, style="dashed",
    arrows=False
)
axes[1].set_title("Augmented Hasse Graph")

plt.tight_layout()
plt.savefig("retail_hasse_comparison.png", dpi=200)
plt.show()
