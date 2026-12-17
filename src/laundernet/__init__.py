"""LaunderNet: comprehensive Ethereum money-laundering detection (thesis RQ1).

Sub-packages
------------
data        Etherscan acquisition, checkpointing, validation, normalization
graph       UMDG (ETTracker baseline), GraphX (thesis Alg. 1) and EMDG
sp          SP-Dataset, Formula 3 label fusion, SP-Graphs, SPD-GNN
scoring     topological / temporal / monetary suspicion and integration
detection   dense subgraph (Alg. 2) and maximum flow (Alg. 3)
baselines   ETTracker, DenseFlow, DenseFlow+
evaluation  Precision, Recall, F1, MCR, Expansion Rate, ablation, reports
"""
__version__ = "1.0.0"
