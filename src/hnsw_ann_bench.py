import time
from hnsw_index import HNSWIndex
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def generate_clustered_embeddings(
    n_vectors: int = 1800,
    dim: int = 64,
    n_clusters: int = 18,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
  """Genera embeddings sintéticos normalizados L2 simulando corpus semántico agrupado."""
  rng = np.random.default_rng(seed)
  centroids = rng.normal(0.0, 1.0, size=(n_clusters, dim)).astype(np.float32)
  centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)

  assigns = rng.integers(0, n_clusters, size=n_vectors)
  noise = rng.normal(0.0, 0.28, size=(n_vectors, dim)).astype(np.float32)
  vecs = centroids[assigns] + noise
  vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

  n_queries = 100
  q_assigns = rng.integers(0, n_clusters, size=n_queries)
  q_noise = rng.normal(0.0, 0.30, size=(n_queries, dim)).astype(np.float32)
  queries = centroids[q_assigns] + q_noise
  queries /= np.linalg.norm(queries, axis=1, keepdims=True)
  return vecs, queries


def exact_flat_search(
    corpus: np.ndarray, queries: np.ndarray, k: int = 10
) -> tuple[np.ndarray, float]:
  """Búsqueda exacta por fuerza bruta (producto punto coseno)."""
  t0 = time.perf_counter()
  sims = queries @ corpus.T
  topk_idx = np.argpartition(-sims, k, axis=1)[:, :k]
  elapsed_ms = ((time.perf_counter() - t0) / len(queries)) * 1000.0
  return topk_idx, elapsed_ms


def main():
  n_vectors, dim, k = 1800, 64, 10
  corpus, queries = generate_clustered_embeddings(n_vectors=n_vectors, dim=dim, n_clusters=18, seed=42)

  print(f"Building HNSW Index (N={n_vectors}, dim={dim}, M=12, ef_construction=64)...")
  t0 = time.perf_counter()
  index = HNSWIndex(M=12, ef_construction=64, metric="cosine", seed=42)
  for v in corpus:
    index.insert(v)
  build_sec = time.perf_counter() - t0
  print(f"Index built in {build_sec:.2f}s across {len(index.layers)} layers.")

  exact_neighbors, flat_ms = exact_flat_search(corpus, queries, k=k)
  exact_sets = [set(row.tolist()) for row in exact_neighbors]

  ef_values = [10, 16, 24, 36, 54, 80, 120]
  bench_rows = []
  for ef in ef_values:
    t0 = time.perf_counter()
    recalls = []
    for qi, q in enumerate(queries):
      res = index.search(q, k=k, ef_search=ef)
      found_ids = {nid for nid, _ in res}
      recalls.append(len(found_ids & exact_sets[qi]) / k)
    avg_ms = ((time.perf_counter() - t0) / len(queries)) * 1000.0
    qps = 1000.0 / max(avg_ms, 1e-6)
    bench_rows.append({
        "ef_search": ef,
        "recall_at_10": float(np.mean(recalls)) * 100.0,
        "latency_ms": avg_ms,
        "qps": qps,
        "speedup_vs_exact": flat_ms / max(avg_ms, 1e-6),
    })

  df_bench = pd.DataFrame(bench_rows)
  df_layers = pd.DataFrame(index.layer_stats())

  print("\nHNSW ef_search Recall@10 vs. Latency Benchmark:")
  print(df_bench.round(3).to_string(index=False))
  print(f"\nExact Brute-Force Flat Scan Latency: {flat_ms:.4f} ms/query")
  print("\nHierarchical Layer Connectivity:")
  print(df_layers.to_string(index=False))

  fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.0), dpi=150)

  # Panel 1: Recall@10 vs. Latencia (ms)
  axes[0].plot(
      df_bench["latency_ms"],
      df_bench["recall_at_10"],
      marker="o",
      linewidth=2.3,
      color="#2563eb",
      label="HNSW (ef_search sweep)",
  )
  for _, row in df_bench.iterrows():
    axes[0].annotate(
        f"ef={int(row['ef_search'])}",
        (row["latency_ms"], row["recall_at_10"]),
        textcoords="offset points",
        xytext=(5, -10),
        fontsize=7.6,
    )
  axes[0].set_xlabel("Average Query Latency (ms/query)")
  axes[0].set_ylabel("Recall@10 (%)")
  axes[0].set_title("1. Recall@10 vs. Query Latency Curve", fontsize=10.5, fontweight="bold")
  axes[0].grid(True, linestyle="--", alpha=0.35)
  axes[0].legend(fontsize=8.3, loc="lower right")

  # Panel 2: Throughput (QPS) vs. ef_search
  axes[1].bar(
      [str(int(e)) for e in df_bench["ef_search"]],
      df_bench["qps"],
      color="#10b981",
      width=0.58,
      edgecolor="#111827",
      linewidth=0.8,
  )
  axes[1].set_xlabel("Exploration Parameter (ef_search)")
  axes[1].set_ylabel("Throughput (Queries / Second)")
  axes[1].set_title("2. HNSW Query Throughput Across ef_search", fontsize=10.5, fontweight="bold")
  axes[1].grid(axis="y", linestyle="--", alpha=0.35)

  # Panel 3: Distribución exponencial de nodos por capa
  bars = axes[2].bar(
      [f"L{int(l)}" for l in df_layers["layer"]],
      df_layers["nodes"],
      color="#7c3aed",
      width=0.55,
      edgecolor="#111827",
      linewidth=0.8,
  )
  axes[2].set_yscale("log")
  axes[2].set_xlabel("HNSW Hierarchy Layer")
  axes[2].set_ylabel("Node Count (log scale)")
  axes[2].set_title("3. Exponential Layer Node Distribution", fontsize=10.5, fontweight="bold")
  axes[2].grid(axis="y", linestyle="--", alpha=0.35)
  for bar, n_val in zip(bars, df_layers["nodes"]):
    axes[2].text(
        bar.get_x() + bar.get_width() / 2.0,
        n_val * 1.15,
        f"{int(n_val)}",
        ha="center",
        va="bottom",
        fontsize=8.4,
        fontweight="bold",
    )

  plt.tight_layout()
  plt.savefig("hnsw_ann_benchmark_report.png")
  print("\nReport saved as: hnsw_ann_benchmark_report.png")


if __name__ == "__main__":
  main()
