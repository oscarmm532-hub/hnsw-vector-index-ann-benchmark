import heapq
import math
import numpy as np


class HNSWIndex:
  """Implementación modular desde cero de Hierarchical Navigable Small World (HNSW)."""

  def __init__(
      self,
      M: int = 12,
      ef_construction: int = 64,
      metric: str = "cosine",
      seed: int = 42,
  ):
    self.M = M
    self.M_max0 = M * 2
    self.ef_construction = ef_construction
    self.metric = metric
    self.m_L = 1.0 / math.log(max(M, 2))
    self.rng = np.random.default_rng(seed)

    self.vectors: list[np.ndarray] = []
    # layers[level][node_id] = list of neighbor node_ids
    self.layers: list[dict[int, list[int]]] = []
    self.entry_point: int | None = None
    self.max_level: int = -1

  def _distance(self, a: np.ndarray, b: np.ndarray) -> float:
    if self.metric == "cosine":
      return float(1.0 - np.dot(a, b))
    diff = a - b
    return float(np.dot(diff, diff))

  def _sample_level(self) -> int:
    u = max(self.rng.random(), 1e-12)
    return int(-math.log(u) * self.m_L)

  def _search_layer_greedy(
      self, query: np.ndarray, entry_id: int, level: int
  ) -> int:
    """Búsqueda greedy de un solo candidato en las capas superiores."""
    curr_id = entry_id
    curr_dist = self._distance(query, self.vectors[curr_id])
    improved = True
    while improved:
      improved = False
      for nb in self.layers[level].get(curr_id, []):
        d = self._distance(query, self.vectors[nb])
        if d < curr_dist:
          curr_dist = d
          curr_id = nb
          improved = True
    return curr_id

  def _search_layer_ef(
      self, query: np.ndarray, entry_id: int, ef: int, level: int
  ) -> list[tuple[float, int]]:
    """Búsqueda beam con cola de prioridad de tamaño ef en la capa objetivo."""
    entry_dist = self._distance(query, self.vectors[entry_id])
    visited = {entry_id}
    # min-heap de candidatos por explorar: (dist, node_id)
    candidates: list[tuple[float, int]] = [(entry_dist, entry_id)]
    # max-heap simulado con distancia negativa: (-dist, node_id)
    results: list[tuple[float, int]] = [(-entry_dist, entry_id)]

    while candidates:
      curr_dist, curr_id = heapq.heappop(candidates)
      worst_dist = -results[0][0]
      if curr_dist > worst_dist and len(results) >= ef:
        break

      for nb in self.layers[level].get(curr_id, []):
        if nb in visited:
          continue
        visited.add(nb)
        d = self._distance(query, self.vectors[nb])
        worst_dist = -results[0][0]
        if d < worst_dist or len(results) < ef:
          heapq.heappush(candidates, (d, nb))
          heapq.heappush(results, (-d, nb))
          if len(results) > ef:
            heapq.heappop(results)

    return sorted([(-d, nid) for d, nid in results], key=lambda x: x[0])

  def _select_neighbors_simple(
      self, candidates: list[tuple[float, int]], max_m: int
  ) -> list[int]:
    return [nid for _, nid in candidates[:max_m]]

  def insert(self, vec: np.ndarray) -> int:
    """Inserta un vector normalizado en el grafo jerárquico multicapa."""
    node_id = len(self.vectors)
    v = vec.astype(np.float32)
    if self.metric == "cosine":
      norm = np.linalg.norm(v)
      if norm > 0:
        v = v / norm
    self.vectors.append(v)

    node_level = self._sample_level()
    while len(self.layers) <= node_level:
      self.layers.append({})

    if self.entry_point is None:
      for lvl in range(node_level + 1):
        self.layers[lvl][node_id] = []
      self.entry_point = node_id
      self.max_level = node_level
      return node_id

    curr_ep = self.entry_point
    # 1. Descenso greedy en capas superiores
    for lvl in range(self.max_level, node_level, -1):
      curr_ep = self._search_layer_greedy(v, curr_ep, lvl)

    # 2. Conexión bidireccional desde node_level hasta capa 0
    for lvl in range(min(node_level, self.max_level), -1, -1):
      candidates = self._search_layer_ef(v, curr_ep, self.ef_construction, lvl)
      max_m = self.M_max0 if lvl == 0 else self.M
      neighbors = self._select_neighbors_simple(candidates, max_m)

      self.layers[lvl][node_id] = neighbors
      for nb in neighbors:
        nb_links = self.layers[lvl].setdefault(nb, [])
        nb_links.append(node_id)
        if len(nb_links) > max_m:
          scored = [
              (self._distance(self.vectors[nb], self.vectors[other]), other)
              for other in nb_links
          ]
          scored.sort(key=lambda x: x[0])
          self.layers[lvl][nb] = [other for _, other in scored[:max_m]]

      if candidates:
        curr_ep = candidates[0][1]

    if node_level > self.max_level:
      self.entry_point = node_id
      self.max_level = node_level

    return node_id

  def search(self, query: np.ndarray, k: int = 10, ef_search: int = 32) -> list[tuple[int, float]]:
    """Retorna los top-k vecinos aproximados como [(node_id, distance), ...]."""
    if self.entry_point is None:
      return []
    q = query.astype(np.float32)
    if self.metric == "cosine":
      norm = np.linalg.norm(q)
      if norm > 0:
        q = q / norm

    curr_ep = self.entry_point
    for lvl in range(self.max_level, 0, -1):
      curr_ep = self._search_layer_greedy(q, curr_ep, lvl)

    ef = max(ef_search, k)
    results = self._search_layer_ef(q, curr_ep, ef, level=0)
    return [(nid, dist) for dist, nid in results[:k]]

  def layer_stats(self) -> list[dict]:
    """Devuelve conteo de nodos y grado medio por cada capa del índice."""
    stats = []
    for lvl, adj in enumerate(self.layers):
      n_nodes = len(adj)
      avg_deg = float(np.mean([len(nb) for nb in adj.values()])) if n_nodes else 0.0
      stats.append({"layer": lvl, "nodes": n_nodes, "avg_degree": round(avg_deg, 2)})
    return stats
