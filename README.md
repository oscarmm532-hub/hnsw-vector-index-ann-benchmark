# HNSW Vector Index & Approximate Nearest Neighbors (ANN) Benchmark

A from-scratch **Hierarchical Navigable Small World (HNSW)** vector search engine built with **Python**, **NumPy**, **Pandas**, and **Matplotlib** that indexes normalized high-dimensional embeddings into a multi-layer proximity graph, benchmarks **Recall@10 vs. query latency (QPS)** across `ef_search` values against exact brute-force flat scan, and analyzes exponential layer connectivity.

## Modular HNSW Multi-Layer Graph Search Architecture
```mermaid
flowchart LR
    A["Clustered L2 Embeddings<br/>N = 1,800 • d = 64"] --> B["Exponential Level Sampling<br/>Multi-Layer Insertion & Degree M"]
    B --> C["Upper-Layer Greedy Descent<br/>Fast Coarse Navigation"]
    C --> D["Layer 0 Beam Search (ef_search)<br/>Priority Queue Exploration"]
    D --> E["ANN Benchmark Report<br/>Recall@10 • QPS • Layer Stats"]
```

## Recall@10 vs. Latency & Layer Distribution Report
<img width="441" height="158" alt="image" src="https://github.com/user-attachments/assets/1cb8f78e-7380-4f36-9861-58df7982b9a4" />

## Project Structure
* `src/hnsw_index.py` — Implements a modular from-scratch **HNSW** index featuring exponential level sampling (`m_L = 1 / ln(M)`), cosine/L2 distance support, greedy upper-layer descent, heap-based beam search (`ef_construction` / `ef_search`), bidirectional neighbor pruning capped at `M` (`2M` on layer 0), and layer connectivity diagnostics.
* `src/hnsw_ann_bench.py` — Generates synthetic L2-normalized clustered embeddings simulating semantic corpora, compares HNSW against exact NumPy brute-force dot-product scan, sweeps `ef_search` values (`10` to `120`) to measure Recall@10, latency, throughput (QPS), and speedup, and exports `hnsw_ann_benchmark_report.png`.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Sub-Linear Approximate Search:** Navigates sparse upper skip-layers greedily before refining top candidates on dense layer 0 via a bounded beam priority queue.
* **Explicit Recall–Latency Tuning:** Demonstrates how adjusting `ef_search` cleanly trades query throughput (QPS) for higher Recall@10 without rebuilding the index.
* **Bounded Graph Degree:** Prunes excess bidirectional edges per node to keep memory footprint predictable and graph navigation fast.

## How to Run Locally
```bash
git clone [https://github.com/oscarmm532-hub/hnsw-vector-index-ann-benchmark.git](https://github.com/oscarmm532-hub/hnsw-vector-index-ann-benchmark.git)
cd hnsw-vector-index-ann-benchmark
pip install -r requirements.txt
python src/hnsw_ann_bench.py
```


