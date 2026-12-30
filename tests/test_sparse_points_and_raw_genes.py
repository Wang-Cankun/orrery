"""Regression tests for sparse-view lossless point packets (#18) and Scanpy raw.X gene indexing (#19)."""
from __future__ import annotations

import struct
import zlib
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from click.testing import CliRunner
from fastapi.testclient import TestClient

import orrery
from orrery import analysis
from orrery.bundle import Bundle
from orrery.cli import main as cli_main
from orrery.pyramid import LEAF
from orrery.server import create_app


def _unpack_batch(data: bytes) -> list[tuple[int, int, int, int, bytes]]:
    out = []
    at = 0
    while at < len(data):
        kind, size_q, cnt16, mass, length = struct.unpack_from("<BBHII", data, at)
        payload = data[at + 12 : at + 12 + length]
        at += 12 + length
        out.append((kind, size_q * 4, cnt16, mass, payload))
    assert at == len(data)
    return out


def test_small_dataset_uses_lossless_point_packets_with_legend_colors(tmp_path: Path):
    rng = np.random.default_rng(18)
    n = 2638
    labels = ["CD4 T cells", "CD14+ Monocytes", "B cells", "NK cells"]
    codes = rng.integers(0, len(labels), size=n)
    centers = np.array([[-3.0, -2.0], [3.0, -2.0], [-2.5, 3.0], [2.5, 2.5]], dtype=np.float32)
    xy = centers[codes] + rng.normal(0.0, 0.4, size=(n, 2)).astype(np.float32)
    adata = ad.AnnData(
        X=sp.csr_matrix((n, 4), dtype=np.float32),
        obs=pd.DataFrame({"louvain": pd.Categorical([labels[c] for c in codes])}, index=[f"c{i}" for i in range(n)]),
        obsm={"X_umap": xy},
    )
    bundle_dir = orrery.build(adata, tmp_path / "small.orrery", gene_index=False)
    bundle = Bundle(bundle_dir)
    try:
        atlas = bundle.primary_atlas()
        assert atlas.point_map is True
        expected_palette = set(atlas.layers["louvain"][0].tolist())
    finally:
        bundle.close()

    app = create_app([bundle_dir])
    with TestClient(app) as client:
        cat = client.post("/call/catalog", json={}).json()
        atlas_id = cat["maps"][0]["id"]
        rev = cat["maps"][0]["rev"]

        # Coarse fit-to-window zoom (z=1, 4 tiles) must emit lossless point packets (kind=2), never lossy WebP (kind=1)
        resp = client.post(
            "/tiles/batch",
            json={
                "atlas": atlas_id,
                "rev": rev,
                "by": "louvain",
                "codec": 6,
                "tiles": [[1, x, y] for y in (0, 1) for x in (0, 1)],
            },
        )
        assert resp.status_code == 200
        frames = _unpack_batch(resp.content)
        assert len(frames) == 4
        total_mass = 0
        observed_rgba: set[int] = set()
        for kind, _size, cnt16, mass, payload in frames:
            if mass == 0:
                assert kind == 0
                continue
            assert kind == 2, f"Expected lossless point packet (kind=2), got kind={kind}"
            assert cnt16 == mass
            total_mass += mass
            raw = zlib.decompress(payload, wbits=-15)
            assert len(raw) == mass * 8
            # De-transpose 8 byte planes back into (mass, 8) and extract u32 RGBA colors
            pts = np.frombuffer(raw, dtype=np.uint8).reshape(8, mass).T
            rgba = np.ascontiguousarray(pts[:, 4:8]).view("<u4").ravel()
            observed_rgba.update(int(c) for c in np.unique(rgba))
        assert total_mass == n
        assert observed_rgba == expected_palette


def test_large_dataset_keeps_webp_overview_and_switches_to_points_on_sparse_zoom(tmp_path: Path):
    rng = np.random.default_rng(180)
    n_dense = LEAF + 7232  # 40,000 cells in top-left quadrant
    n_sparse = 1200  # 1,200 cells isolated in bottom-right quadrant
    n = n_dense + n_sparse

    xy_dense = rng.uniform(0.05, 0.35, size=(n_dense, 2)).astype(np.float32)
    xy_sparse = rng.uniform(0.70, 0.92, size=(n_sparse, 2)).astype(np.float32)
    xy = np.vstack([xy_dense, xy_sparse])
    # Add two tiny markers at corners so normalized bounds stay predictable
    labels = ["Dense"] * n_dense + ["Rare"] * n_sparse
    X = sp.csr_matrix(rng.poisson(0.3, size=(n, 6)).astype(np.float32))
    adata = ad.AnnData(
        X=X,
        obs=pd.DataFrame({"cell_type": pd.Categorical(labels)}, index=[f"c{i}" for i in range(n)]),
        var=pd.DataFrame(index=[f"G{i}" for i in range(6)]),
        obsm={"X_umap": xy},
    )
    bundle_dir = orrery.build(adata, tmp_path / "large.orrery", workers=2)
    bundle = Bundle(bundle_dir)
    try:
        atlas = bundle.primary_atlas()
        assert atlas.point_map is False
        # Identify the z=2 tile holding the sparse cluster
        sparse_tiles = []
        for y in range(4):
            for x in range(4):
                lo, hi = atlas.interval(2, x, y)
                if 0 < (hi - lo) <= n_sparse:
                    sparse_tiles.append([2, x, y])
        assert len(sparse_tiles) >= 1
    finally:
        bundle.close()

    app = create_app([bundle_dir])
    with TestClient(app) as client:
        cat = client.post("/call/catalog", json={}).json()
        atlas_id = cat["maps"][0]["id"]
        rev = cat["maps"][0]["rev"]

        # Whole-atlas overview (z=0, > LEAF cells) stays WebP density (kind=1)
        r_over = client.post(
            "/tiles/batch",
            json={"atlas": atlas_id, "rev": rev, "by": "cell_type", "codec": 6, "tiles": [[0, 0, 0]]},
        )
        assert r_over.status_code == 200
        f_over = _unpack_batch(r_over.content)
        assert len(f_over) == 1
        assert f_over[0][0] == 1
        assert f_over[0][3] == n

        # Sparse zoomed-in view at z=2 (< 5) switches to exact lossless points (kind=2)
        r_sparse = client.post(
            "/tiles/batch",
            json={"atlas": atlas_id, "rev": rev, "by": "cell_type", "codec": 6, "tiles": sparse_tiles},
        )
        assert r_sparse.status_code == 200
        f_sparse = _unpack_batch(r_sparse.content)
        assert sum(f[3] for f in f_sparse) == n_sparse
        assert all(f[0] == 2 for f in f_sparse if f[3] > 0)

        # Gene expression overlay on sparse view also uses lossless points (kind=2)
        expr = client.post("/call/expression", json={"atlas": atlas_id, "rev": rev, "genes": ["G0"]}).json()
        while True:
            snap = client.post("/call/job", json={"job": expr["job"]}).json()
            if snap["state"] == "done":
                token = snap["result"]["token"]
                break
            assert snap["state"] != "failed"
        r_expr = client.post(
            "/tiles/batch",
            json={"atlas": atlas_id, "rev": rev, "by": "cell_type", "layer": token, "codec": 6, "tiles": sparse_tiles},
        )
        assert r_expr.status_code == 200
        f_expr = _unpack_batch(r_expr.content)
        assert all(f[0] == 2 for f in f_expr if f[3] > 0)


def _make_scanpy_scaled_h5ad(path: Path) -> tuple[Path, int, int]:
    rng = np.random.default_rng(19)
    n_obs = 240
    n_raw_genes = 120
    n_hvg = 30
    types = np.array([0] * 120 + [1] * 120)

    # Full log-normalized non-negative expression in raw.X
    raw_dense = np.zeros((n_obs, n_raw_genes), dtype=np.float32)
    # Gene 0 ("CST3"): expressed in ~40% of cells (mostly group 0)
    cst3_mask = np.zeros(n_obs, dtype=bool)
    cst3_mask[:96] = True
    raw_dense[cst3_mask, 0] = rng.uniform(1.0, 4.0, size=int(cst3_mask.sum())).astype(np.float32)
    # Gene 1 ("GZMB"): expressed in 90% of group 1 and 5% of group 0
    raw_dense[120:228, 1] = rng.uniform(1.5, 4.5, size=108).astype(np.float32)
    raw_dense[:6, 1] = rng.uniform(0.5, 1.5, size=6).astype(np.float32)
    # Gene 80 ("LYZ"): ONLY present in raw.X (outside first 30 HVGs)
    lyz_mask = rng.random(n_obs) < 0.6
    raw_dense[lyz_mask, 80] = rng.uniform(1.0, 5.0, size=int(lyz_mask.sum())).astype(np.float32)
    # Background sparse expression on non-sentinel genes
    bg = rng.random((n_obs, n_raw_genes)) < 0.15
    bg[:, [0, 1, 80]] = False
    raw_dense = np.where((raw_dense == 0) & bg, rng.uniform(0.2, 2.0, size=(n_obs, n_raw_genes)).astype(np.float32), raw_dense)

    raw_names = [f"G{i}" for i in range(n_raw_genes)]
    raw_names[0] = "CST3"
    raw_names[1] = "GZMB"
    raw_names[80] = "LYZ"

    full = ad.AnnData(
        X=sp.csr_matrix(raw_dense),
        obs=pd.DataFrame(
            {"louvain": pd.Categorical(["Monocytes" if t == 0 else "NK cells" for t in types])},
            index=[f"cell_{i}" for i in range(n_obs)],
        ),
        var=pd.DataFrame(index=raw_names),
        obsm={"X_umap": rng.normal(size=(n_obs, 2)).astype(np.float32)},
    )

    # Subset to first 30 HVGs and z-score scale X (classic sc.pp.scale)
    hvg = full[:, :n_hvg].copy()
    x_dense = hvg.X.toarray().astype(np.float32)
    mu = x_dense.mean(axis=0, keepdims=True)
    sd = np.maximum(x_dense.std(axis=0, keepdims=True), 1e-6)
    hvg.X = np.clip((x_dense - mu) / sd, -10.0, 10.0).astype(np.float32)
    hvg.raw = full
    hvg.write_h5ad(path)
    return path, int((raw_dense[:, 0] > 0).sum()), int((raw_dense[:, 80] > 0).sum())


def test_scanpy_scaled_x_prefers_raw_x_for_genes_overlay_and_markers(tmp_path: Path):
    h5, expected_cst3, expected_lyz = _make_scanpy_scaled_h5ad(tmp_path / "pbmc_like.h5ad")

    # Backed .h5ad ingest with default gene_source='auto'
    bundle_dir = orrery.build(h5, tmp_path / "pbmc_like.orrery")
    b = Bundle(bundle_dir)
    try:
        g = b.genes
        assert g is not None
        assert g.source_slot == "raw.X"
        assert g.is_scaled is False
        assert g.n_genes == 120

        cst3_hits = g.search("CST3", limit=5)
        assert len(cst3_hits) == 1
        assert cst3_hits[0]["expressing_cells"] == expected_cst3
        assert np.isclose(cst3_hits[0]["pct_expressing"], round(100.0 * expected_cst3 / 240, 2))

        lyz_hits = g.search("LYZ", limit=5)
        assert len(lyz_hits) == 1
        assert lyz_hits[0]["expressing_cells"] == expected_lyz

        # Expression overlay count must match gene list count identically
        atlas = b.primary_atlas()
        _, info = analysis.expression_overlay(b, atlas, ["CST3"])
        assert info["expressing"] == expected_cst3
        assert info["is_scaled"] is False
        assert info["source_slot"] == "raw.X"

        # Markers for NK cells vs Monocytes reflect true raw.X expressing percentages
        nk_id = atlas.fields["louvain"]["names"].index("NK cells")
        nk_rows = np.flatnonzero(atlas.columns["louvain"] == nk_id).astype("<u4")
        m_res = analysis.markers(b, atlas, nk_rows, top_n=10)
        assert m_res["is_scaled"] is False
        gzmb = next(x for x in m_res["markers"] if x["gene"] == "GZMB")
        assert np.isclose(gzmb["pct_a"], 108 / 120, atol=1e-6)
        assert np.isclose(gzmb["pct_b"], 6 / 120, atol=1e-6)
    finally:
        b.close()

    # Explicit gene_source='X' override indexes scaled X and marks is_scaled=True (hiding fake 100% expressing)
    b_scaled = Bundle(orrery.build(h5, tmp_path / "pbmc_scaled_x.orrery", gene_source="X"))
    try:
        gs = b_scaled.genes
        assert gs is not None
        assert gs.source_slot == "X"
        assert gs.is_scaled is True
        assert gs.n_genes == 30
        cst3_s = gs.search("CST3", limit=1)[0]
        assert cst3_s["expressing_cells"] is None
        assert cst3_s["pct_expressing"] is None
        assert cst3_s["is_scaled"] is True

        atlas_s = b_scaled.primary_atlas()
        _, info_s = analysis.expression_overlay(b_scaled, atlas_s, ["CST3"])
        assert info_s["expressing"] is None
        assert info_s["is_scaled"] is True

        nk_id = atlas_s.fields["louvain"]["names"].index("NK cells")
        nk_rows = np.flatnonzero(atlas_s.columns["louvain"] == nk_id).astype("<u4")
        m_s = analysis.markers(b_scaled, atlas_s, nk_rows, top_n=10)
        assert m_s["is_scaled"] is True
        assert all(item["pct_a"] is None and item["pct_b"] is None for item in m_s["markers"])
    finally:
        b_scaled.close()

    # CLI --gene-source flag roundtrip
    runner = CliRunner()
    cli_out = tmp_path / "cli_x.orrery"
    res = runner.invoke(cli_main, ["build", str(h5), "-o", str(cli_out), "--gene-source", "X"])
    assert res.exit_code == 0
    assert orrery.info(cli_out)["genes_source_slot"] == "X"


def test_hvg_subsetted_nonnegative_x_and_full_same_size_x_rules(tmp_path: Path):
    rng = np.random.default_rng(190)
    n_obs = 80

    # Case 1: Non-negative HVG-subsetted X (20 genes) + full raw UMI counts in raw.X (80 genes) -> uses raw.X & log1p-normalizes
    raw_counts = (rng.poisson(1.5, size=(n_obs, 80)) * 10).astype(np.float32)
    raw_counts[0, 0] = 50.0  # ensure max > 30 integer raw counts
    full = ad.AnnData(
        X=sp.csr_matrix(raw_counts),
        obs=pd.DataFrame({"cell_type": ["A", "B"] * (n_obs // 2)}, index=[f"c{i}" for i in range(n_obs)]),
        var=pd.DataFrame(index=[f"G{i}" for i in range(80)]),
        obsm={"X_umap": rng.normal(size=(n_obs, 2)).astype(np.float32)},
    )
    sub = full[:, :20].copy()
    sub.X = sp.csr_matrix(np.log1p(sub.X.toarray()).astype(np.float32))
    sub.raw = full
    b_sub = Bundle(orrery.build(sub, tmp_path / "sub_raw.orrery"))
    try:
        assert b_sub.genes is not None
        assert b_sub.genes.source_slot == "raw.X"
        assert b_sub.genes.n_genes == 80
        assert b_sub.genes.is_scaled is False
        assert float(b_sub.genes.data.max()) < 15.0  # log1p(CP10K) normalized, not raw integer counts
    finally:
        b_sub.close()

    # Case 2: CELLxGENE-style non-negative full-gene log1p X (80 genes) + raw counts raw.X (same 80 genes) -> preserves X
    full_norm = full.copy()
    full_norm.X = sp.csr_matrix(np.log1p(raw_counts / 10.0).astype(np.float32))
    full_norm.raw = full
    b_same = Bundle(orrery.build(full_norm, tmp_path / "same_nvars.orrery"))
    try:
        assert b_same.genes is not None
        assert b_same.genes.source_slot == "X"
        assert b_same.genes.n_genes == 80
        assert b_same.genes.is_scaled is False
    finally:
        b_same.close()

    # Case 3: Scaled X with NO raw.X -> indexes X with is_scaled=True, and explicit gene_source='raw' raises
    a_no_raw = ad.AnnData(
        X=rng.normal(size=(n_obs, 20)).astype(np.float32),
        obs=pd.DataFrame({"cell_type": ["A", "B"] * (n_obs // 2)}, index=[f"c{i}" for i in range(n_obs)]),
        var=pd.DataFrame(index=[f"G{i}" for i in range(20)]),
        obsm={"X_umap": rng.normal(size=(n_obs, 2)).astype(np.float32)},
    )
    b_nr = Bundle(orrery.build(a_no_raw, tmp_path / "scaled_no_raw.orrery"))
    try:
        assert b_nr.genes is not None
        assert b_nr.genes.source_slot == "X"
        assert b_nr.genes.is_scaled is True
        assert b_nr.genes.search("G0")[0]["pct_expressing"] is None
    finally:
        b_nr.close()

    with pytest.raises(ValueError, match="raw.X"):
        orrery.build(a_no_raw, tmp_path / "fail_raw.orrery", gene_source="raw")


def test_edge_cases_small_scaled_overlay_missing_raw_x_empty_x_and_f32_underflow(tmp_path: Path):
    import h5py

    rng = np.random.default_rng(199)
    n_obs = 60  # <= 100 cells

    # Finding 1: small scaled atlas (<= 100 cells) keeps true [min, max] range for all-negative & all-positive genes
    X_small = rng.normal(size=(n_obs, 4)).astype(np.float32)
    X_small[:, 0] = np.linspace(-3.0, -0.5, n_obs, dtype=np.float32)
    X_small[:, 1] = np.linspace(2.0, 5.0, n_obs, dtype=np.float32)
    a_small = ad.AnnData(
        X=X_small,
        obs=pd.DataFrame({"cell_type": ["A", "B"] * (n_obs // 2)}, index=[f"c{i}" for i in range(n_obs)]),
        var=pd.DataFrame(index=["ALL_NEG", "ALL_POS", "G2", "G3"]),
        obsm={"X_umap": rng.normal(size=(n_obs, 2)).astype(np.float32)},
    )
    b_small = Bundle(orrery.build(a_small, tmp_path / "small_scaled.orrery"))
    try:
        atlas = b_small.primary_atlas()
        _, info_neg = analysis.expression_overlay(b_small, atlas, ["ALL_NEG"])
        assert np.isclose(info_neg["min"], -3.0, atol=1e-5)
        assert np.isclose(info_neg["max"], -0.5, atol=1e-5)
        _, info_pos = analysis.expression_overlay(b_small, atlas, ["ALL_POS"])
        assert np.isclose(info_pos["min"], 2.0, atol=1e-5)
        assert np.isclose(info_pos["max"], 5.0, atol=1e-5)
    finally:
        b_small.close()

    # Finding 2: backed .h5ad with raw/ group missing raw/X must not crash ingest
    h5_bad_raw = tmp_path / "raw_no_x.h5ad"
    a_br = ad.AnnData(
        X=sp.csr_matrix(rng.uniform(0.0, 3.0, size=(n_obs, 6)).astype(np.float32)),
        obs=pd.DataFrame({"cell_type": ["A", "B"] * (n_obs // 2)}, index=[f"c{i}" for i in range(n_obs)]),
        var=pd.DataFrame(index=[f"G{i}" for i in range(6)]),
        obsm={"X_umap": rng.normal(size=(n_obs, 2)).astype(np.float32)},
    )
    a_br.raw = a_br.copy()
    a_br.write_h5ad(h5_bad_raw)
    with h5py.File(h5_bad_raw, "r+") as fh:
        del fh["raw"]["X"]
    b_br = Bundle(orrery.build(h5_bad_raw, tmp_path / "raw_no_x.orrery"))
    try:
        assert b_br.genes is not None
        assert b_br.genes.source_slot == "X"
        assert b_br.genes.n_genes == 6
    finally:
        b_br.close()

    # Finding 4: float64 sparse entry underflowing to 0 in float32 + tiny -1e-7 dust must match overlay expressing == 0
    X_uf = sp.lil_matrix((n_obs, 2), dtype=np.float64)
    X_uf[0, 0] = 1e-50  # underflows to 0.0 in float32
    X_uf[1, 0] = -1e-7  # survives float32, >= -1e-6 so not classified as scaled
    X_uf[2, 1] = 2.0
    a_uf = ad.AnnData(
        X=X_uf.tocsr(),
        obs=pd.DataFrame({"cell_type": ["A", "B"] * (n_obs // 2)}, index=[f"c{i}" for i in range(n_obs)]),
        var=pd.DataFrame(index=["UF", "REAL"]),
        obsm={"X_umap": rng.normal(size=(n_obs, 2)).astype(np.float32)},
    )
    b_uf = Bundle(orrery.build(a_uf, tmp_path / "underflow.orrery"))
    try:
        g_uf = b_uf.genes
        assert g_uf is not None
        hit = g_uf.search("UF", limit=1)[0]
        _, ov = analysis.expression_overlay(b_uf, b_uf.primary_atlas(), ["UF"])
        assert hit["expressing_cells"] == 0
        assert ov["expressing"] == 0
    finally:
        b_uf.close()

    # Finding 5: all-zero X with same n_vars as populated non-negative raw.X falls back to raw.X
    a_empty_x = ad.AnnData(
        X=sp.csr_matrix((n_obs, 6), dtype=np.float32),
        obs=pd.DataFrame({"cell_type": ["A", "B"] * (n_obs // 2)}, index=[f"c{i}" for i in range(n_obs)]),
        var=pd.DataFrame(index=[f"G{i}" for i in range(6)]),
        obsm={"X_umap": rng.normal(size=(n_obs, 2)).astype(np.float32)},
    )
    a_empty_x.raw = ad.AnnData(
        X=sp.csr_matrix(rng.uniform(0.5, 3.0, size=(n_obs, 6)).astype(np.float32)),
        obs=a_empty_x.obs.copy(),
        var=a_empty_x.var.copy(),
    )
    b_ex = Bundle(orrery.build(a_empty_x, tmp_path / "empty_x_raw.orrery"))
    try:
        assert b_ex.genes is not None
        assert b_ex.genes.source_slot == "raw.X"
        assert b_ex.genes.n_genes == 6
    finally:
        b_ex.close()


def test_round2_audit_regressions_raw_without_x_dust_ranking_and_scaled_markers(tmp_path: Path):
    import h5py

    from orrery.ingest import inspect_source

    rng = np.random.default_rng(202)
    n_obs = 60

    # 1. Backed .h5ad with X deleted AND raw/ missing raw/X must not crash auto-PCA and inspect_source reports has_expression=False
    h5_no_expr = tmp_path / "no_x_raw_no_x.h5ad"
    a0 = ad.AnnData(
        X=sp.csr_matrix(rng.uniform(0.0, 2.0, size=(n_obs, 6)).astype(np.float32)),
        obs=pd.DataFrame({"cell_type": ["A", "B"] * (n_obs // 2)}, index=[f"c{i}" for i in range(n_obs)]),
        var=pd.DataFrame(index=[f"G{i}" for i in range(6)]),
        obsm={"X_umap": rng.normal(size=(n_obs, 2)).astype(np.float32)},
    )
    a0.raw = a0.copy()
    a0.write_h5ad(h5_no_expr)
    with h5py.File(h5_no_expr, "r+") as fh:
        del fh["X"]
        del fh["raw"]["X"]
    assert inspect_source(h5_no_expr)["has_expression"] is False
    b0 = Bundle(orrery.build(h5_no_expr, tmp_path / "no_x_raw_no_x.orrery"))
    try:
        assert b0.cells == n_obs
        assert b0.genes is None
        assert b0.spaces == {}
    finally:
        b0.close()

    # 2. Non-scaled matrix with tiny -1e-7 dust must rank truly positive genes first and give pct_a=pct_b=0 for dust
    X_dust = np.zeros((n_obs, 3), dtype=np.float32)
    X_dust[:50, 0] = -1e-7  # DUST: 50 stored non-zeros, 0 positive cells
    X_dust[:25, 1] = 2.0    # TWENTYFIVE: 25 positive cells
    X_dust[:10, 2] = 2.0    # TEN: 10 positive cells
    a_dust = ad.AnnData(
        X=sp.csr_matrix(X_dust),
        obs=pd.DataFrame({"cell_type": ["A"] * 30 + ["B"] * 30}, index=[f"c{i}" for i in range(n_obs)]),
        var=pd.DataFrame(index=["DUST", "TWENTYFIVE", "TEN"]),
        obsm={"X_umap": rng.normal(size=(n_obs, 2)).astype(np.float32)},
    )
    b_dust = Bundle(orrery.build(a_dust, tmp_path / "dust.orrery"))
    try:
        g = b_dust.genes
        assert g is not None and g.is_scaled is False
        top = g.search("", limit=5)
        assert [x["gene"] for x in top] == ["TWENTYFIVE", "TEN"]
        m_dust = analysis.markers(b_dust, b_dust.primary_atlas(), np.arange(30, dtype="<u4"), top_n=10)
        all_m = {x["gene"]: x for x in m_dust["markers"] + m_dust["downregulated"]}
        if "DUST" in all_m:
            assert all_m["DUST"]["pct_a"] == 0.0
            assert all_m["DUST"]["pct_b"] == 0.0
    finally:
        b_dust.close()

    # 3. Scaled markers return mean_diff = mean_a - mean_b and log2fc = None (no bogus / ln(2) on z-scores)
    X_sc = np.zeros((n_obs, 3), dtype=np.float32)
    X_sc[:30, 0] = 3.0 + rng.normal(0, 0.05, 30).astype(np.float32)
    X_sc[30:, 0] = -3.0 + rng.normal(0, 0.05, 30).astype(np.float32)
    X_sc[:, 1] = rng.normal(0, 1.0, n_obs).astype(np.float32)
    X_sc[:, 2] = rng.normal(0, 1.0, n_obs).astype(np.float32)
    a_sc = ad.AnnData(
        X=X_sc,
        obs=pd.DataFrame({"cell_type": ["A"] * 30 + ["B"] * 30}, index=[f"c{i}" for i in range(n_obs)]),
        var=pd.DataFrame(index=["Z_SEP", "Z_N1", "Z_N2"]),
        obsm={"X_umap": rng.normal(size=(n_obs, 2)).astype(np.float32)},
    )
    b_sc = Bundle(orrery.build(a_sc, tmp_path / "scaled_markers.orrery"))
    try:
        m_sc = analysis.markers(b_sc, b_sc.primary_atlas(), np.arange(30, dtype="<u4"), top_n=5)
        assert m_sc["is_scaled"] is True
        z_hit = next(x for x in m_sc["markers"] if x["gene"] == "Z_SEP")
        assert z_hit["log2fc"] is None
        assert np.isclose(z_hit["mean_diff"], z_hit["mean_a"] - z_hit["mean_b"], atol=1e-6)
        assert np.isclose(z_hit["mean_diff"], 6.0, atol=0.2)
    finally:
        b_sc.close()

    # 4. All-zero X with populated scaled raw.X falls back cleanly to raw.X (consistent with X is None)
    a_zero_sc = ad.AnnData(
        X=sp.csr_matrix((n_obs, 3), dtype=np.float32),
        obs=a_sc.obs.copy(),
        var=a_sc.var.copy(),
        obsm={"X_umap": rng.normal(size=(n_obs, 2)).astype(np.float32)},
    )
    a_zero_sc.raw = a_sc.copy()
    b_zsc = Bundle(orrery.build(a_zero_sc, tmp_path / "zero_x_scaled_raw.orrery"))
    try:
        assert b_zsc.genes is not None
        assert b_zsc.genes.source_slot == "raw.X"
        assert b_zsc.genes.is_scaled is True
    finally:
        b_zsc.close()


def test_legacy_top_level_raw_x_h5ad_layout_is_indexed(tmp_path: Path):
    import h5py

    h5, expected_cst3, expected_lyz = _make_scanpy_scaled_h5ad(tmp_path / "legacy_raw.h5ad")
    # Convert modern HDF5 raw/{X,var} into legacy AnnData (<0.7) top-level raw.X and raw.var groups
    with h5py.File(h5, "r+") as fh:
        fh.move("raw/X", "raw.X")
        fh.move("raw/var", "raw.var")
        del fh["raw"]

    b = Bundle(orrery.build(h5, tmp_path / "legacy_raw.orrery"))
    try:
        g = b.genes
        assert g is not None
        assert g.source_slot == "raw.X"
        assert g.is_scaled is False
        assert g.n_genes == 120
        assert g.search("CST3", limit=1)[0]["expressing_cells"] == expected_cst3
        assert g.search("LYZ", limit=1)[0]["expressing_cells"] == expected_lyz
    finally:
        b.close()
