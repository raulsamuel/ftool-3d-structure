#!/usr/bin/env python3
"""
Ftool 3D Manual — Pórticos Espaciais e Grelhas (Padrão EESC-USP / Prof. Humberto Breves Coda)
Aplicação web interativa em Streamlit que reutiliza diretamente o motor de cálculo de solver.py.
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import inspect
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

# Importar solver primeiro garante configuração de MPLCONFIGDIR antes do PyNiteFEA
# e recarrega automaticamente no Streamlit Cloud quando solver.py é atualizado via Git push
import solver as _solver_mod

_SOLVER_PATH = Path(__file__).resolve().parent / "solver.py"
_solver_mtime = _SOLVER_PATH.stat().st_mtime_ns if _SOLVER_PATH.exists() else None
if getattr(_solver_mod, "_LOADED_MTIME_NS", None) != _solver_mtime or not hasattr(
    _solver_mod, "EFFORT_DISPLAY_LABELS"
):
    _solver_mod = importlib.reload(_solver_mod)
    _solver_mod._LOADED_MTIME_NS = _solver_mtime

EFFORT_DISPLAY_LABELS = getattr(
    _solver_mod,
    "EFFORT_DISPLAY_LABELS",
    {"N": "N", "Vy": "Qy", "Vz": "Qz", "T": "Mt", "My": "My", "Mz": "Mz"},
)

from solver import (
    EPS,
    MemberResults,
    build_and_solve_model,
    build_diagram_figure,
    build_member_results,
    build_structure_3d_figure,
    build_truss_model_figure,
    build_truss_normal_figure,
    classify_axial_force,
    clean_val,
    compute_corner_transfers,
    compute_desired_local_axes,
    compute_reactions_and_equilibrium,
    detect_truss_plane,
    eval_member_effort,
    expand_nodal_loads,
    is_pure_out_of_plane_grid,
    is_truss_2d,
    normalize_releases,
    parse_direction_vector,
    parse_input_json,
    poly_eval,
    poly_extrema_in_segment,
    poly_format,
    pynite_default_axes,
    vec_str,
)

st.set_page_config(
    page_title="Ftool 3D Manual — Pórticos e Grelhas (EESC-USP)",
    page_icon="🏗️",
    layout="wide",
)

ROOT_DIR = Path(__file__).resolve().parent
QUESTOES_DIR = ROOT_DIR / "questoes"

ROT_RELEASE_KEYS = ("Rxi", "Ryi", "Rzi", "Rxj", "Ryj", "Rzj")
TRANS_RELEASE_KEYS = ("Dxi", "Dyi", "Dzi", "Dxj", "Dyj", "Dzj")
SUPPORT_DOFS = ("DX", "DY", "DZ", "RX", "RY", "RZ")
NODAL_LOAD_DOFS = ("FX", "FY", "FZ", "MX", "MY", "MZ")
DIST_LOAD_DIRS = ["FX", "FY", "FZ", "Fx", "Fy", "Fz"]
PT_LOAD_DIRS = ["FX", "FY", "FZ", "Fx", "Fy", "Fz", "MX", "MY", "MZ", "Mx", "My", "Mz"]
EFFORTS_META = [
    ("N", "Esforço Normal N", "force", False),
    ("Vy", "Cortante Qy", "force", False),
    ("Vz", "Cortante Qz", "force", False),
    ("T", "Momento Torçor Mt", "moment", False),
    ("My", "Momento Fletor My (Lado da Fibra Tracionada)", "moment", True),
    ("Mz", "Momento Fletor Mz (Lado da Fibra Tracionada)", "moment", True),
]
GRID_EFFORTS = ("Vy", "Mz", "T")


def _stretch_kw(func: Any) -> dict[str, Any]:
    """Usa width='stretch' quando suportado pela versão do Streamlit; caso contrário use_container_width=True."""
    try:
        params = inspect.signature(func).parameters
        if "width" in params:
            return {"width": "stretch"}
    except (TypeError, ValueError):
        pass
    return {"use_container_width": True}


def _is_missing(val: Any) -> bool:
    if val is None:
        return True
    try:
        res = pd.isna(val)
        if isinstance(res, (bool, np.bool_)):
            return bool(res)
    except Exception:
        pass
    return False


def _clean_str(val: Any) -> str:
    if _is_missing(val):
        return ""
    return str(val).strip()


def _safe_float(val: Any, default: float | None = None) -> float | None:
    if _is_missing(val):
        return default
    if isinstance(val, str) and not val.strip():
        return default
    return float(val)


def normalize_raw_dict(raw: dict[str, Any], default_name: str = "estrutura") -> dict[str, Any]:
    """Espelha a normalização de solver.parse_input_json para dicionários em memória."""
    data = copy.deepcopy(raw)
    nos_raw = data.get("nos", [])
    if isinstance(nos_raw, dict):
        data["nos"] = [
            {"id": str(nid), "x": float(coords[0]), "y": float(coords[1]), "z": float(coords[2])}
            for nid, coords in nos_raw.items()
        ]
    else:
        nos_norm = []
        for n in nos_raw:
            nos_norm.append(
                {
                    "id": str(n["id"]),
                    "x": float(n["x"]),
                    "y": float(n["y"]),
                    "z": float(n["z"]),
                }
            )
        data["nos"] = nos_norm

    data.setdefault("nome", default_name)
    data.setdefault("titulo", data["nome"])
    data.setdefault("tipo", "portico_espacial")
    data.setdefault("eixo_vertical", None)
    data.setdefault("unidades", {"forca": "kN", "comprimento": "m"})
    data["unidades"].setdefault("forca", "kN")
    data["unidades"].setdefault("comprimento", "m")
    data.setdefault("materiais", {"padrao": {"E": 1_000_000.0, "G": 500_000.0, "nu": 0.25, "rho": 0.0}})
    data.setdefault("secoes", {"padrao": {"A": 1.0, "Iy": 1.0, "Iz": 1.0, "J": 1.0}})
    data.setdefault("barras", [])
    data.setdefault("apoios", [])
    data.setdefault("cargas_nodais", [])
    data.setdefault("cargas_concentradas_barra", [])
    data.setdefault("cargas_distribuidas_barra", [])
    return data


def _format_axis_for_editor(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, (list, tuple, np.ndarray)):
        return ", ".join(f"{float(c):g}" for c in val)
    return str(val).strip()


def parse_axis_text(txt: Any, member_id: str, axis_name: str) -> list[float] | None:
    """Converte entrada textual ('+Z', '-Y', '0, 1, 0', '[0, 0, 1]') em vetor [vx, vy, vz]."""
    s = _clean_str(txt)
    if not s:
        return None
    try:
        vec = parse_direction_vector(s)
        if vec is not None:
            return [float(vec[0]), float(vec[1]), float(vec[2])]
    except ValueError:
        pass

    cleaned = s.strip("[]() ")
    parts = [p for p in re.split(r"[\s,;]+", cleaned) if p]
    if len(parts) != 3:
        raise ValueError(
            f"Barra '{member_id}': {axis_name} inválido ({s!r}). "
            "Use +X/-X/+Y/-Y/+Z/-Z ou 3 componentes (ex.: '0, 1, 0')."
        )
    try:
        vals = [float(p) for p in parts]
    except ValueError as exc:
        raise ValueError(
            f"Barra '{member_id}': {axis_name} contém valor não numérico ({s!r})."
        ) from exc
    if math.sqrt(sum(v * v for v in vals)) < 1e-12:
        raise ValueError(f"Barra '{member_id}': {axis_name} não pode ser vetor nulo.")
    return vals


def _typed_df(rows: list[dict[str, Any]], schema: dict[str, str]) -> pd.DataFrame:
    """Constrói DataFrame com dtypes explícitos por coluna mesmo quando vazio."""
    if not rows:
        return pd.DataFrame({col: pd.Series(dtype=dtype) for col, dtype in schema.items()})
    df = pd.DataFrame(rows)
    for col, dtype in schema.items():
        if col not in df.columns:
            df[col] = pd.Series(dtype=dtype)
        elif dtype == "bool":
            df[col] = df[col].fillna(False).astype(bool)
        elif dtype == "float64":
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
        elif dtype == "string":
            df[col] = df[col].fillna("").astype(str).astype("string")
    return df[list(schema.keys())]


NOS_SCHEMA = {"id": "string", "x": "float64", "y": "float64", "z": "float64"}
BARRAS_SCHEMA = {
    "id": "string",
    "no_i": "string",
    "no_j": "string",
    "eixo_y_local": "string",
    "eixo_z_local": "string",
    "rotacao_x_graus": "float64",
    "E": "float64",
    "G": "float64",
    "A": "float64",
    "Iy": "float64",
    "Iz": "float64",
    "J": "float64",
    "Rxi": "bool",
    "Ryi": "bool",
    "Rzi": "bool",
    "Rxj": "bool",
    "Ryj": "bool",
    "Rzj": "bool",
    "lib_trans": "string",
}
APOIOS_SCHEMA = {
    "no": "string",
    "DX": "bool",
    "DY": "bool",
    "DZ": "bool",
    "RX": "bool",
    "RY": "bool",
    "RZ": "bool",
    "descricao": "string",
}
CNOD_SCHEMA = {
    "no": "string",
    "FX": "float64",
    "FY": "float64",
    "FZ": "float64",
    "MX": "float64",
    "MY": "float64",
    "MZ": "float64",
}
CDIST_SCHEMA = {
    "barra": "string",
    "direcao": "string",
    "w1": "float64",
    "w2": "float64",
    "x1": "float64",
    "x2": "float64",
}
CCONC_SCHEMA = {
    "barra": "string",
    "direcao": "string",
    "valor": "float64",
    "x": "float64",
}


def dict_to_tables(data: dict[str, Any]) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    """Converte um dicionário normalizado do solver em metadados e DataFrames tipados."""
    meta = {
        "nome": str(data.get("nome", "estrutura")),
        "titulo": str(data.get("titulo", data.get("nome", "Estrutura 3D"))),
        "tipo": str(data.get("tipo", "portico_espacial")).lower(),
        "eixo_vertical": data.get("eixo_vertical"),
        "forca_unit": str(data.get("unidades", {}).get("forca", "kN")),
        "comp_unit": str(data.get("unidades", {}).get("comprimento", "m")),
    }
    if meta["tipo"] not in ("portico_espacial", "grelha", "trelica_2d"):
        meta["tipo"] = "portico_espacial"

    nos_rows = [
        {"id": str(n["id"]), "x": float(n["x"]), "y": float(n["y"]), "z": float(n["z"])}
        for n in data.get("nos", [])
    ]

    materiais = data.get("materiais", {})
    secoes = data.get("secoes", {})
    default_mat_name = next(iter(materiais.keys()), "padrao")
    default_sec_name = next(iter(secoes.keys()), "padrao")
    default_mat = materiais.get(default_mat_name, {"E": 1_000_000.0, "G": 500_000.0, "nu": 0.25})
    default_sec = secoes.get(default_sec_name, {"A": 1.0, "Iy": 1.0, "Iz": 1.0, "J": 1.0})

    barras_rows = []
    for b in data.get("barras", []):
        mat = materiais.get(str(b.get("material", default_mat_name)), default_mat)
        sec = secoes.get(str(b.get("secao", default_sec_name)), default_sec)
        E_val = float(mat.get("E", 1_000_000.0))
        nu_val = float(mat.get("nu", 0.25))
        G_val = float(mat.get("G", E_val / (2.0 * (1.0 + nu_val))))

        eixos_locais = b.get("eixos_locais") if isinstance(b.get("eixos_locais"), dict) else {}
        y_raw = eixos_locais.get("y", b.get("vetor_y_local"))
        z_raw = eixos_locais.get("z", b.get("vetor_z_local"))
        rot_raw = b.get("rotacao_x_graus")
        rot_val = np.nan if rot_raw is None else float(rot_raw)

        rel = normalize_releases(b.get("rotulas"))
        trans_list = [k for k in TRANS_RELEASE_KEYS if rel.get(k, False)]

        row = {
            "id": str(b["id"]),
            "no_i": str(b["no_i"]),
            "no_j": str(b["no_j"]),
            "eixo_y_local": _format_axis_for_editor(y_raw),
            "eixo_z_local": _format_axis_for_editor(z_raw),
            "rotacao_x_graus": rot_val,
            "E": E_val,
            "G": G_val,
            "A": float(sec.get("A", 1.0)),
            "Iy": float(sec.get("Iy", 1.0)),
            "Iz": float(sec.get("Iz", 1.0)),
            "J": float(sec.get("J", 1.0)),
            "lib_trans": ", ".join(trans_list),
        }
        for rk in ROT_RELEASE_KEYS:
            row[rk] = bool(rel.get(rk, False))
        barras_rows.append(row)

    apoios_rows = []
    for ap in data.get("apoios", []):
        apoios_rows.append(
            {
                "no": str(ap["no"]),
                "DX": bool(ap.get("DX", False)),
                "DY": bool(ap.get("DY", False)),
                "DZ": bool(ap.get("DZ", False)),
                "RX": bool(ap.get("RX", False)),
                "RY": bool(ap.get("RY", False)),
                "RZ": bool(ap.get("RZ", False)),
                "descricao": str(ap.get("descricao", "") or ""),
            }
        )

    # Agrega cargas nodais por nó (suportando formato compacto ou direcional)
    nodal_agg: dict[str, dict[str, float]] = {}
    for no, direction, val in expand_nodal_loads(data.get("cargas_nodais", [])):
        entry = nodal_agg.setdefault(no, {d: 0.0 for d in NODAL_LOAD_DOFS})
        if direction in entry:
            entry[direction] += float(val)
    cnod_rows = [{"no": no, **vals} for no, vals in nodal_agg.items()]

    cdist_rows = []
    for dist in data.get("cargas_distribuidas_barra", []):
        w1 = float(dist["w1"])
        w2 = float(dist.get("w2", w1))
        x1 = dist.get("x1")
        x2 = dist.get("x2")
        cdist_rows.append(
            {
                "barra": str(dist["barra"]),
                "direcao": str(dist["direcao"]),
                "w1": w1,
                "w2": w2,
                "x1": np.nan if x1 is None else float(x1),
                "x2": np.nan if x2 is None else float(x2),
            }
        )

    cconc_rows = []
    for pt in data.get("cargas_concentradas_barra", []):
        cconc_rows.append(
            {
                "barra": str(pt["barra"]),
                "direcao": str(pt["direcao"]),
                "valor": float(pt["valor"]),
                "x": float(pt["x"]),
            }
        )

    dfs = {
        "nos": _typed_df(nos_rows, NOS_SCHEMA),
        "barras": _typed_df(barras_rows, BARRAS_SCHEMA),
        "apoios": _typed_df(apoios_rows, APOIOS_SCHEMA),
        "cnod": _typed_df(cnod_rows, CNOD_SCHEMA),
        "cdist": _typed_df(cdist_rows, CDIST_SCHEMA),
        "cconc": _typed_df(cconc_rows, CCONC_SCHEMA),
    }
    return meta, dfs


def tables_to_dict(
    meta: dict[str, Any],
    df_nos: pd.DataFrame,
    df_barras: pd.DataFrame,
    df_apoios: pd.DataFrame,
    df_cnod: pd.DataFrame,
    df_cdist: pd.DataFrame,
    df_cconc: pd.DataFrame,
) -> dict[str, Any]:
    """Converte as tabelas editadas de volta para o dicionário JSON compatível com solver.py."""
    nos: list[dict[str, Any]] = []
    for row in df_nos.to_dict(orient="records"):
        nid = _clean_str(row.get("id"))
        x = _safe_float(row.get("x"))
        y = _safe_float(row.get("y"))
        z = _safe_float(row.get("z"))
        if not nid and x is None and y is None and z is None:
            continue
        if not nid:
            raise ValueError("Existe um nó sem identificador ('id') na tabela de Nós.")
        if x is None or y is None or z is None:
            raise ValueError(f"Nó '{nid}' possui coordenada (x, y ou z) vazia.")
        nos.append({"id": nid, "x": float(x), "y": float(y), "z": float(z)})

    materiais: dict[str, dict[str, float]] = {}
    mat_lookup: dict[tuple[float, float], str] = {}
    secoes: dict[str, dict[str, float]] = {}
    sec_lookup: dict[tuple[float, float, float, float], str] = {}

    barras: list[dict[str, Any]] = []
    is_truss = str(meta.get("tipo", "")).strip().lower() == "trelica_2d"
    eixo_v_clean = str(meta.get("eixo_vertical") or "").strip().upper().lstrip("+-")
    truss_plane = "XZ" if eixo_v_clean == "Z" else "XY"

    for row in df_barras.to_dict(orient="records"):
        bid = _clean_str(row.get("id"))
        ni = _clean_str(row.get("no_i"))
        nj = _clean_str(row.get("no_j"))
        if not bid and not ni and not nj:
            continue
        if not bid or not ni or not nj:
            raise ValueError("Cada barra deve ter 'id', 'no_i' e 'no_j' preenchidos.")

        E_val = _safe_float(row.get("E"), 1_000_000.0)
        G_val = _safe_float(row.get("G"), 500_000.0)
        A_val = _safe_float(row.get("A"), 1.0)
        Iy_val = _safe_float(row.get("Iy"), 1.0)
        Iz_val = _safe_float(row.get("Iz"), 1.0)
        J_val = _safe_float(row.get("J"), 1.0)

        mat_key = (float(E_val), float(G_val))
        if mat_key not in mat_lookup:
            mat_name = "padrao" if not materiais else f"mat_{len(materiais) + 1}"
            nu_est = (E_val / (2.0 * G_val)) - 1.0 if G_val > 0 else 0.25
            nu_est = float(np.clip(nu_est, 0.0, 0.49)) if abs(nu_est - 0.25) > 1e-6 else 0.25
            materiais[mat_name] = {"E": float(E_val), "G": float(G_val), "nu": nu_est, "rho": 0.0}
            mat_lookup[mat_key] = mat_name
        mat_name = mat_lookup[mat_key]

        sec_key = (float(A_val), float(Iy_val), float(Iz_val), float(J_val))
        if sec_key not in sec_lookup:
            sec_name = "padrao" if not secoes else f"sec_{len(secoes) + 1}"
            secoes[sec_name] = {
                "A": float(A_val),
                "Iy": float(Iy_val),
                "Iz": float(Iz_val),
                "J": float(J_val),
            }
            sec_lookup[sec_key] = sec_name
        sec_name = sec_lookup[sec_key]

        y_vec = parse_axis_text(row.get("eixo_y_local"), bid, "eixo_y_local")
        z_vec = parse_axis_text(row.get("eixo_z_local"), bid, "eixo_z_local")
        rot_x = _safe_float(row.get("rotacao_x_graus"), None)

        rotulas: dict[str, bool] = {}
        for rk in ROT_RELEASE_KEYS:
            if bool(row.get(rk, False)) and not _is_missing(row.get(rk)):
                rotulas[rk] = True
        lib_trans_txt = _clean_str(row.get("lib_trans"))
        if lib_trans_txt:
            for tok in re.split(r"[\s,;]+", lib_trans_txt):
                if not tok:
                    continue
                norm = normalize_releases([tok])
                for k, v in norm.items():
                    if v:
                        rotulas[k] = True

        barra_dict: dict[str, Any] = {
            "id": bid,
            "no_i": ni,
            "no_j": nj,
            "material": mat_name,
            "secao": sec_name,
        }
        if not is_truss:
            if y_vec is not None or z_vec is not None:
                eixos_dict: dict[str, list[float]] = {}
                if y_vec is not None:
                    eixos_dict["y"] = y_vec
                if z_vec is not None:
                    eixos_dict["z"] = z_vec
                barra_dict["eixos_locais"] = eixos_dict
            if rot_x is not None:
                barra_dict["rotacao_x_graus"] = float(rot_x)
            if rotulas:
                barra_dict["rotulas"] = rotulas

        barras.append(barra_dict)

    if not materiais:
        materiais["padrao"] = {"E": 1_000_000.0, "G": 500_000.0, "nu": 0.25, "rho": 0.0}
    if not secoes:
        secoes["padrao"] = {"A": 1.0, "Iy": 1.0, "Iz": 1.0, "J": 1.0}

    apoios: list[dict[str, Any]] = []
    for row in df_apoios.to_dict(orient="records"):
        no = _clean_str(row.get("no"))
        if not no:
            continue
        ap_dict: dict[str, Any] = {"no": no}
        for dof in SUPPORT_DOFS:
            val = row.get(dof, False)
            ap_dict[dof] = False if _is_missing(val) else bool(val)
        desc = _clean_str(row.get("descricao"))
        if desc:
            ap_dict["descricao"] = desc
        apoios.append(ap_dict)

    cargas_nodais: list[dict[str, Any]] = []
    for row in df_cnod.to_dict(orient="records"):
        no = _clean_str(row.get("no"))
        if not no:
            continue
        entry: dict[str, Any] = {"no": no}
        has_nonzero = False
        for dof in NODAL_LOAD_DOFS:
            val = float(_safe_float(row.get(dof), 0.0) or 0.0)
            if is_truss:
                if dof.startswith("M"):
                    val = 0.0
                elif truss_plane == "XY" and dof == "FZ":
                    val = 0.0
                elif truss_plane == "XZ" and dof == "FY":
                    val = 0.0
            entry[dof] = val
            if abs(val) > EPS:
                has_nonzero = True
        if has_nonzero:
            cargas_nodais.append(entry)

    cargas_distribuidas_barra: list[dict[str, Any]] = []
    for row in df_cdist.to_dict(orient="records"):
        bid = _clean_str(row.get("barra"))
        direcao = _clean_str(row.get("direcao")) or "FZ"
        w1 = _safe_float(row.get("w1"))
        w2 = _safe_float(row.get("w2"))
        if not bid and w1 is None and w2 is None:
            continue
        if not bid:
            raise ValueError("Existe uma carga distribuída sem barra especificada.")
        if direcao not in DIST_LOAD_DIRS:
            raise ValueError(
                f"Carga distribuída na barra '{bid}': direção inválida ({direcao!r}). Use {DIST_LOAD_DIRS}."
            )
        w1_val = 0.0 if w1 is None else float(w1)
        w2_val = w1_val if w2 is None else float(w2)
        x1_val = _safe_float(row.get("x1"), None)
        x2_val = _safe_float(row.get("x2"), None)
        if abs(w1_val) <= EPS and abs(w2_val) <= EPS:
            continue
        dist_dict: dict[str, Any] = {
            "barra": bid,
            "direcao": direcao,
            "w1": w1_val,
            "w2": w2_val,
        }
        if x1_val is not None:
            dist_dict["x1"] = float(x1_val)
        if x2_val is not None:
            dist_dict["x2"] = float(x2_val)
        cargas_distribuidas_barra.append(dist_dict)

    cargas_concentradas_barra: list[dict[str, Any]] = []
    for row in df_cconc.to_dict(orient="records"):
        bid = _clean_str(row.get("barra"))
        direcao = _clean_str(row.get("direcao")) or "FZ"
        val = _safe_float(row.get("valor"))
        x_pos = _safe_float(row.get("x"))
        if not bid and val is None and x_pos is None:
            continue
        if not bid:
            raise ValueError("Existe uma carga concentrada no vão sem barra especificada.")
        if direcao not in PT_LOAD_DIRS:
            raise ValueError(
                f"Carga concentrada na barra '{bid}': direção inválida ({direcao!r}). Use {PT_LOAD_DIRS}."
            )
        val_f = 0.0 if val is None else float(val)
        x_f = 0.0 if x_pos is None else float(x_pos)
        if abs(val_f) <= EPS:
            continue
        cargas_concentradas_barra.append(
            {"barra": bid, "direcao": direcao, "valor": val_f, "x": x_f}
        )

    return {
        "nome": _clean_str(meta.get("nome")) or "estrutura",
        "titulo": _clean_str(meta.get("titulo")) or _clean_str(meta.get("nome")) or "Estrutura 3D",
        "tipo": meta.get("tipo", "portico_espacial"),
        "eixo_vertical": meta.get("eixo_vertical"),
        "unidades": {
            "forca": _clean_str(meta.get("forca_unit")) or "kN",
            "comprimento": _clean_str(meta.get("comp_unit")) or "m",
        },
        "materiais": materiais,
        "secoes": secoes,
        "nos": nos,
        "barras": barras,
        "apoios": apoios,
        "cargas_nodais": cargas_nodais,
        "cargas_concentradas_barra": [] if is_truss else cargas_concentradas_barra,
        "cargas_distribuidas_barra": [] if is_truss else cargas_distribuidas_barra,
    }


def validate_structure_data(data: dict[str, Any]) -> list[str]:
    """Valida consistência geométrica, conectividade, propriedades e restrições antes do solver."""
    errors: list[str] = []
    nos = data.get("nos", [])
    barras = data.get("barras", [])
    apoios = data.get("apoios", [])

    if len(nos) < 2:
        errors.append("Defina pelo menos 2 nós na estrutura.")
    if len(barras) < 1:
        errors.append("Defina pelo menos 1 barra conectando os nós.")

    node_map: dict[str, np.ndarray] = {}
    for n in nos:
        nid = str(n["id"])
        if nid in node_map:
            errors.append(f"Nó duplicado encontrado: '{nid}'.")
        node_map[nid] = np.array([float(n["x"]), float(n["y"]), float(n["z"])], dtype=float)

    bar_lengths: dict[str, float] = {}
    for b in barras:
        bid = str(b["id"])
        if bid in bar_lengths:
            errors.append(f"Barra duplicada encontrada: '{bid}'.")
        ni, nj = str(b["no_i"]), str(b["no_j"])
        if ni not in node_map:
            errors.append(f"Barra '{bid}': nó inicial '{ni}' não existe na tabela de Nós.")
        if nj not in node_map:
            errors.append(f"Barra '{bid}': nó final '{nj}' não existe na tabela de Nós.")
        if ni == nj:
            errors.append(f"Barra '{bid}': nó inicial e final são iguais ('{ni}').")
        elif ni in node_map and nj in node_map:
            L = float(np.linalg.norm(node_map[nj] - node_map[ni]))
            if L < 1e-9:
                errors.append(f"Barra '{bid}': comprimento nulo entre os nós '{ni}' e '{nj}'.")
            bar_lengths[bid] = L

    for mat_name, mat in data.get("materiais", {}).items():
        if float(mat.get("E", 0.0)) <= 0 or float(mat.get("G", 0.0)) <= 0:
            errors.append(f"Material '{mat_name}': E e G devem ser estritamente positivos.")

    for sec_name, sec in data.get("secoes", {}).items():
        for prop in ("A", "Iy", "Iz", "J"):
            if float(sec.get(prop, 0.0)) <= 0:
                errors.append(f"Seção '{sec_name}': propriedade '{prop}' deve ser estritamente positiva.")

    active_support = False
    seen_support_nodes: set[str] = set()
    for ap in apoios:
        no = str(ap["no"])
        if no not in node_map:
            errors.append(f"Apoio no nó '{no}': nó não existe na tabela de Nós.")
        if no in seen_support_nodes:
            errors.append(f"Apoio duplicado para o nó '{no}'.")
        seen_support_nodes.add(no)
        if any(bool(ap.get(d, False)) for d in SUPPORT_DOFS):
            active_support = True

    if not active_support:
        errors.append("Defina pelo menos 1 apoio com alguma restrição (DX..RZ) marcada.")

    if is_truss_2d(data):
        try:
            plane = detect_truss_plane(data)
            in_dofs = ("DX", "DY") if plane == "XY" else ("DX", "DZ")
            in_restraints = sum(1 for ap in apoios for d in in_dofs if bool(ap.get(d, False)))
            if in_restraints < 3:
                errors.append(
                    f"Treliça 2D no plano {plane} requer pelo menos 3 restrições de apoio no plano ({', '.join(in_dofs)}) para equilíbrio isostático/estável."
                )
        except ValueError as exc:
            errors.append(str(exc))

    for c in data.get("cargas_nodais", []):
        if str(c["no"]) not in node_map:
            errors.append(f"Carga nodal no nó '{c['no']}': nó não existe na tabela de Nós.")

    for dist in data.get("cargas_distribuidas_barra", []):
        bid = str(dist["barra"])
        if bid not in bar_lengths:
            errors.append(f"Carga distribuída na barra '{bid}': barra não existe.")
        else:
            L = bar_lengths[bid]
            x1 = 0.0 if dist.get("x1") is None else float(dist["x1"])
            x2 = L if dist.get("x2") is None else float(dist["x2"])
            if x1 < -1e-9 or x2 > L + 1e-9 or x2 <= x1 + 1e-9:
                errors.append(
                    f"Carga distribuída na barra '{bid}': intervalo [x1={x1:g}, x2={x2:g}] inválido para L={L:g}."
                )

    for pt in data.get("cargas_concentradas_barra", []):
        bid = str(pt["barra"])
        if bid not in bar_lengths:
            errors.append(f"Carga concentrada na barra '{bid}': barra não existe.")
        else:
            L = bar_lengths[bid]
            x_pt = float(pt["x"])
            if x_pt < -1e-9 or x_pt > L + 1e-9:
                errors.append(f"Carga concentrada na barra '{bid}': posição x={x_pt:g} fora de [0, {L:g}].")

    return errors


def build_geometric_preview_data(
    data: dict[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, MemberResults]] | None:
    """Monta dados geométricos mínimos (eixos locais) para exibir o Modelo 3D mesmo se o solver falhar."""
    try:
        node_coords = {
            str(n["id"]): np.array([float(n["x"]), float(n["y"]), float(n["z"])], dtype=float)
            for n in data.get("nos", [])
        }
        results_map: dict[str, MemberResults] = {}
        eixo_vertical = data.get("eixo_vertical")
        for b in data.get("barras", []):
            bid = str(b["id"])
            ni, nj = str(b["no_i"]), str(b["no_j"])
            pi, pj = node_coords[ni], node_coords[nj]
            L = float(np.linalg.norm(pj - pi))
            if L < 1e-9:
                return None
            rot = b.get("rotacao_x_graus")
            if rot is not None:
                x_loc, y_def, z_def = pynite_default_axes(pi, pj)
                th = math.radians(float(rot))
                y_loc = math.cos(th) * y_def + math.sin(th) * z_def
                z_loc = np.cross(x_loc, y_loc)
                src = f"Explícito (rotacao_x_graus={float(rot):.2f}°)"
                rot_val = float(rot)
            else:
                eixos = b.get("eixos_locais")
                x_loc, y_loc, z_loc, src = compute_desired_local_axes(
                    pi,
                    pj,
                    eixo_vertical=eixo_vertical,
                    eixos_locais=eixos,
                    vetor_y_local=b.get("vetor_y_local"),
                    vetor_z_local=b.get("vetor_z_local"),
                )
                rot_val = 0.0
            results_map[bid] = MemberResults(
                member_id=bid,
                node_i=ni,
                node_j=nj,
                length=L,
                x_loc=x_loc,
                y_loc=y_loc,
                z_loc=z_loc,
                rotation_deg=rot_val,
                f_local_ends=np.zeros(12, dtype=float),
                axis_source=src,
            )
        return node_coords, results_map
    except Exception:
        return None


def discover_examples() -> tuple[list[Path], Path | None]:
    """Lista arquivos JSON em questoes/ e identifica a última questão resolvida."""
    if not QUESTOES_DIR.exists():
        return [], None
    files = sorted(QUESTOES_DIR.glob("*.json"), key=lambda p: p.name.lower())
    questoes = [p for p in files if p.stem.lower().startswith("questao_")]
    latest_questao = max(questoes, key=lambda p: (p.stat().st_mtime, p.name.lower())) if questoes else None
    ordered: list[Path] = []
    if latest_questao is not None:
        ordered.append(latest_questao)
    for p in files:
        if p not in ordered:
            ordered.append(p)
    return ordered, latest_questao


def make_blank_structure() -> dict[str, Any]:
    """Estrutura mínima limpa editável para começar do zero."""
    return normalize_raw_dict(
        {
            "nome": "nova_estrutura",
            "titulo": "Nova Estrutura 3D",
            "tipo": "portico_espacial",
            "eixo_vertical": "Z",
            "unidades": {"forca": "kN", "comprimento": "m"},
            "nos": [
                {"id": "A", "x": 0.0, "y": 0.0, "z": 0.0},
                {"id": "B", "x": 4.0, "y": 0.0, "z": 0.0},
            ],
            "barras": [
                {"id": "AB", "no_i": "A", "no_j": "B", "material": "padrao", "secao": "padrao"},
            ],
            "apoios": [
                {"no": "A", "DX": True, "DY": True, "DZ": True, "RX": True, "RY": True, "RZ": True, "descricao": "Engaste"},
            ],
            "cargas_nodais": [
                {"no": "B", "FX": 0.0, "FY": 0.0, "FZ": -10.0, "MX": 0.0, "MY": 0.0, "MZ": 0.0},
            ],
            "cargas_concentradas_barra": [],
            "cargas_distribuidas_barra": [],
        },
        default_name="nova_estrutura",
    )


def make_blank_truss_2d() -> dict[str, Any]:
    """Treliça 2D mínima estável para iniciar do zero."""
    return normalize_raw_dict(
        {
            "nome": "nova_trelica_2d",
            "titulo": "Nova Treliça 2D",
            "tipo": "trelica_2d",
            "eixo_vertical": "Y",
            "unidades": {"forca": "kN", "comprimento": "m"},
            "nos": [
                {"id": "A", "x": 0.0, "y": 0.0, "z": 0.0},
                {"id": "B", "x": 4.0, "y": 0.0, "z": 0.0},
                {"id": "C", "x": 2.0, "y": 3.0, "z": 0.0},
            ],
            "barras": [
                {"id": "AB", "no_i": "A", "no_j": "B", "material": "padrao", "secao": "padrao"},
                {"id": "BC", "no_i": "B", "no_j": "C", "material": "padrao", "secao": "padrao"},
                {"id": "AC", "no_i": "A", "no_j": "C", "material": "padrao", "secao": "padrao"},
            ],
            "apoios": [
                {"no": "A", "DX": True, "DY": True, "DZ": False, "RX": False, "RY": False, "RZ": False, "descricao": "Apoio fixo (2º gênero)"},
                {"no": "B", "DX": False, "DY": True, "DZ": False, "RX": False, "RY": False, "RZ": False, "descricao": "Apoio móvel (1º gênero)"},
            ],
            "cargas_nodais": [
                {"no": "C", "FX": 0.0, "FY": -10.0, "FZ": 0.0, "MX": 0.0, "MY": 0.0, "MZ": 0.0},
            ],
            "cargas_concentradas_barra": [],
            "cargas_distribuidas_barra": [],
        },
        default_name="nova_trelica_2d",
    )


def make_template_structure() -> dict[str, Any]:
    """Template .json didático de exemplo para download e edição em arquivo."""
    return normalize_raw_dict(
        {
            "nome": "template_estrutura_3d",
            "titulo": "Template de Exemplo - Grelha / Pórtico em L",
            "tipo": "grelha",
            "eixo_vertical": "Z",
            "unidades": {"forca": "kN", "comprimento": "m"},
            "nos": [
                {"id": "A", "x": 0.0, "y": 0.0, "z": 0.0},
                {"id": "B", "x": 4.0, "y": 0.0, "z": 0.0},
                {"id": "C", "x": 4.0, "y": 3.0, "z": 0.0},
            ],
            "barras": [
                {
                    "id": "AB",
                    "no_i": "A",
                    "no_j": "B",
                    "material": "padrao",
                    "secao": "padrao",
                    "eixos_locais": {"y": [0.0, 0.0, 1.0]},
                },
                {
                    "id": "BC",
                    "no_i": "B",
                    "no_j": "C",
                    "material": "padrao",
                    "secao": "padrao",
                    "eixos_locais": {"y": [0.0, 0.0, 1.0]},
                },
            ],
            "apoios": [
                {
                    "no": "A",
                    "DX": True,
                    "DY": True,
                    "DZ": True,
                    "RX": True,
                    "RY": True,
                    "RZ": True,
                    "descricao": "Engaste em A",
                },
            ],
            "cargas_nodais": [
                {"no": "C", "FX": 0.0, "FY": 0.0, "FZ": -10.0, "MX": 0.0, "MY": 0.0, "MZ": 0.0},
            ],
            "cargas_concentradas_barra": [],
            "cargas_distribuidas_barra": [
                {"barra": "AB", "direcao": "FZ", "w1": -5.0, "w2": -5.0},
            ],
        },
        default_name="template_estrutura_3d",
    )


def get_example_title(path: Path) -> str:
    """Lê com segurança o campo 'titulo' de um arquivo JSON em questoes/."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return str(raw.get("titulo") or raw.get("nome") or path.stem)
    except Exception:
        return path.stem


def load_into_session(data: dict[str, Any]) -> None:
    """Atualiza os DataFrames base no session_state e incrementa editor_version."""
    meta, dfs = dict_to_tables(data)
    st.session_state["base_meta"] = meta
    st.session_state["base_dfs"] = dfs
    st.session_state["editor_version"] = st.session_state.get("editor_version", 0) + 1


def init_session_state() -> tuple[list[Path], Path | None]:
    examples, latest_q = discover_examples()
    if "editor_version" not in st.session_state:
        st.session_state["editor_version"] = 0
        st.session_state["last_upload_token"] = None
        initial_path = latest_q or (examples[0] if examples else None)
        if initial_path is not None:
            initial_data = parse_input_json(initial_path)
            st.session_state["active_source_label"] = initial_path.name
        else:
            initial_data = make_blank_structure()
            st.session_state["active_source_label"] = "Nova estrutura"
        meta, dfs = dict_to_tables(initial_data)
        st.session_state["base_meta"] = meta
        st.session_state["base_dfs"] = dfs
    return examples, latest_q


def main() -> None:
    examples, latest_q = init_session_state()
    ver = st.session_state["editor_version"]
    base_meta = st.session_state["base_meta"]
    base_dfs = st.session_state["base_dfs"]

    st.title("🏗️ Ftool 3D Manual — Pórticos Espaciais e Grelhas")
    st.caption(
        "Motor matricial **PyNiteFEA** com convenção estrita do **Slide 7 / Prof. Humberto Breves Coda (EESC-USP)**: "
        "eixo local `x` de `i → j`, triedro dextrógiro (`x × y = z`), cortantes `Qy, Qz` no sentido `+y, +z` na face `+x`, "
        "`Mt` em `+x`, `Mz > 0` tracionando `+y` (`dMz/dx = +Qy`), `My > 0` tracionando `+z` (`dMy/dx = +Qz`) e diagramas fletores do lado da **fibra tracionada**."
    )

    # =========================================================================
    # BARRA LATERAL (PASSO A PASSO, EXEMPLOS, IMPORTAR/EXPORTAR JSON E METADADOS)
    # =========================================================================
    with st.sidebar:
        st.info(
            "**Como usar (3 passos):**\n"
            "1. Escolha um **exemplo**, envie um `.json` ou clique em **🆕 Nova estrutura (zerar)**.\n"
            "2. Preencha ou edite **Nós, Barras, Apoios e Cargas** nas abas da tela principal.\n"
            "3. **Valide o Modelo 3D** (geometria, apoios, cargas e tríades locais) antes de conferir os diagramas."
        )

        st.header("📁 Modelos & Exemplos")

        if examples:
            def _fmt_example(p: Path) -> str:
                if latest_q is not None and p == latest_q:
                    return f"⭐ {p.name} — Última questão"
                if p.name == "teste_l.json":
                    return f"🧪 {p.name} — Grelha em L"
                if p.name == "trelica_2d_exemplo.json":
                    return f"🔺 {p.name} — Treliça 2D"
                return f"📄 {p.name}"

            selected_ex = st.selectbox(
                "Exemplos prontos (`questoes/`)",
                options=examples,
                format_func=_fmt_example,
                key="sidebar_example_select",
            )
            st.caption(f"📌 **{selected_ex.name}** — {get_example_title(selected_ex)}")

            if st.button("📂 Carregar exemplo selecionado", type="primary", **_stretch_kw(st.button)):
                loaded = parse_input_json(selected_ex)
                st.session_state["active_source_label"] = selected_ex.name
                load_into_session(loaded)
                st.rerun()
            if st.button(
                "🆕 Nova estrutura (zerar)",
                help="Zera o modelo atual e inicia uma nova estrutura limpa para editar do zero",
                **_stretch_kw(st.button),
            ):
                st.session_state["active_source_label"] = "Nova estrutura"
                blank = make_blank_truss_2d() if base_meta.get("tipo") == "trelica_2d" else make_blank_structure()
                load_into_session(blank)
                st.rerun()
        else:
            if st.button(
                "🆕 Nova estrutura (zerar)",
                help="Zera o modelo atual e inicia uma nova estrutura limpa para editar do zero",
                **_stretch_kw(st.button),
            ):
                st.session_state["active_source_label"] = "Nova estrutura"
                blank = make_blank_truss_2d() if base_meta.get("tipo") == "trelica_2d" else make_blank_structure()
                load_into_session(blank)
                st.rerun()

        st.divider()
        st.subheader("💾 Importar / Exportar (.json)")
        st.caption("Use arquivos `.json` para salvar sua estrutura no PC, compartilhar com colegas ou reabrir depois.")

        uploaded_file = st.file_uploader(
            "Importar estrutura salva (.json)",
            type=["json"],
            help="Carregue um arquivo .json salvo anteriormente ou montado a partir do template.",
        )
        if uploaded_file is not None:
            raw_bytes = uploaded_file.getvalue()
            token = (uploaded_file.name, uploaded_file.size, hashlib.sha256(raw_bytes).hexdigest())
            if token != st.session_state.get("last_upload_token"):
                try:
                    raw_json = json.loads(raw_bytes.decode("utf-8"))
                    norm_json = normalize_raw_dict(raw_json, default_name=Path(uploaded_file.name).stem)
                    st.session_state["last_upload_token"] = token
                    st.session_state["active_source_label"] = f"Upload: {uploaded_file.name}"
                    load_into_session(norm_json)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Erro ao ler JSON enviado: {exc}")

        download_placeholder = st.empty()
        template_json_str = json.dumps(make_template_structure(), indent=2, ensure_ascii=False)
        st.download_button(
            "📄 Baixar template .json de exemplo",
            data=template_json_str,
            file_name="template_estrutura_3d.json",
            mime="application/json",
            key="sidebar_download_template",
            help="Baixa um arquivo .json simples pronto para editar manualmente ou compartilhar.",
            **_stretch_kw(st.download_button),
        )

        st.divider()
        st.subheader("⚙️ Configurações Globais")

        titulo_in = st.text_input("Título do modelo", value=base_meta["titulo"], key=f"meta_titulo_{ver}")
        nome_in = st.text_input("Nome base do arquivo", value=base_meta["nome"], key=f"meta_nome_{ver}")

        tipo_opts = ["portico_espacial", "grelha", "trelica_2d"]
        tipo_labels = {
            "portico_espacial": "Pórtico Espacial 3D",
            "grelha": "Grelha",
            "trelica_2d": "Treliça 2D",
        }
        tipo_idx = tipo_opts.index(base_meta["tipo"]) if base_meta["tipo"] in tipo_opts else 0
        tipo_in = st.selectbox(
            "Tipo estrutural",
            options=tipo_opts,
            index=tipo_idx,
            format_func=lambda t: tipo_labels.get(t, t),
            key=f"meta_tipo_{ver}",
        )

        eixo_opts = [None, "Z", "-Z", "Y", "-Y", "X", "-X"]
        curr_eixo = base_meta.get("eixo_vertical")
        if curr_eixo not in eixo_opts:
            eixo_opts.append(curr_eixo)
        eixo_in = st.selectbox(
            "Eixo vertical global (opcional)",
            options=eixo_opts,
            index=eixo_opts.index(curr_eixo),
            format_func=lambda v: "Nenhum (eixos locais por barra / padrão)" if v is None else f"+{v}" if not str(v).startswith(("-", "+")) else str(v),
            help="Em Treliça 2D, 'Y' seleciona o plano XY (Z=0) e 'Z' seleciona o plano XZ (Y=0).",
            key=f"meta_eixo_{ver}",
        )

        is_truss_mode = tipo_in == "trelica_2d"
        active_plane = "XZ" if str(eixo_in or "").strip().upper().lstrip("+-") == "Z" else "XY"
        if is_truss_mode:
            st.caption(
                f"📐 Plano ativo da Treliça 2D: **{active_plane}** "
                f"({'Z constante' if active_plane == 'XY' else 'Y constante'}). "
                "Altere o eixo vertical acima para `Y` (plano XY) ou `Z` (plano XZ)."
            )

        u1, u2 = st.columns(2)
        with u1:
            forca_in = st.text_input("Unid. Força", value=base_meta["forca_unit"], key=f"meta_uf_{ver}")
        with u2:
            comp_in = st.text_input("Unid. Comprimento", value=base_meta["comp_unit"], key=f"meta_ul_{ver}")

        current_meta = {
            "nome": nome_in,
            "titulo": titulo_in,
            "tipo": tipo_in,
            "eixo_vertical": eixo_in,
            "forca_unit": forca_in,
            "comp_unit": comp_in,
        }

        st.divider()
        st.caption(f"Modelo base atual: `{st.session_state.get('active_source_label', '-')}`")

    # =========================================================================
    # EDITOR INTERATIVO DA ESTRUTURA (NÓS, BARRAS, APOIOS E CARGAS)
    # =========================================================================
    with st.expander("✏️ Editor Interativo da Estrutura (Nós, Barras, Apoios e Cargas)", expanded=True):
        st.info(
            "💡 **Edição direta nas tabelas:** clique em qualquer célula para alterar valores, use a linha **`+`** "
            "no fim da tabela para **adicionar linhas** ou selecione à esquerda e pressione **Delete** (ícone de lixeira) "
            "para **remover**. O **Modelo 3D**, as **reações de apoio** e os **diagramas de esforços** recalculam automaticamente."
        )
        tab_nos, tab_barras, tab_apoios, tab_cargas, tab_json = st.tabs(
            ["📍 Nós", "📏 Barras", "📐 Apoios", "⬇️ Cargas", "📄 JSON Gerado"]
        )

        with tab_nos:
            if is_truss_mode:
                const_coord = "Z = 0" if active_plane == "XY" else "Y = 0"
                st.caption(
                    f"Treliça 2D no plano **{active_plane}**: informe os nós mantendo **{const_coord}** (coordenada fora do plano constante)."
                )
            else:
                st.caption("Adicione, edite ou remova nós com suas coordenadas globais (X, Y, Z).")
            edited_nos = st.data_editor(
                base_dfs["nos"],
                num_rows="dynamic",
                hide_index=True,
                key=f"ed_nos_{ver}",
                column_config={
                    "id": st.column_config.TextColumn("Nó (id)", required=True),
                    "x": st.column_config.NumberColumn(f"X ({comp_in})", format="%.4g"),
                    "y": st.column_config.NumberColumn(f"Y ({comp_in})", format="%.4g"),
                    "z": st.column_config.NumberColumn(f"Z ({comp_in})", format="%.4g"),
                },
                **_stretch_kw(st.data_editor),
            )

        with tab_barras:
            if is_truss_mode:
                st.caption(
                    "Em **Treliça 2D**, todas as barras são modeladas como elementos bi-rotulados (apenas esforço axial `N`, de `no_i → no_j`)."
                )
            else:
                st.caption(
                    "Eixo local `x` sempre aponta de `no_i → no_j`. "
                    "Opcionalmente informe `eixo_y_local` e/ou `eixo_z_local` (ex.: `+Z`, `0, 1, 0`) "
                    "ou `rotacao_x_graus` (deixe vazio para usar o eixo vertical global / padrão automático)."
                )
            barras_order = ["id", "no_i", "no_j", "E", "A"] if is_truss_mode else None
            edited_barras = st.data_editor(
                base_dfs["barras"],
                num_rows="dynamic",
                hide_index=True,
                column_order=barras_order,
                key=f"ed_barras_{ver}",
                column_config={
                    "id": st.column_config.TextColumn("Barra (id)"),
                    "no_i": st.column_config.TextColumn("Nó i"),
                    "no_j": st.column_config.TextColumn("Nó j"),
                    "eixo_y_local": st.column_config.TextColumn(
                        "y local",
                        help="Direção global (+Y, +Z...) ou vetor (0, 1, 0). Deixe vazio se não especificado.",
                    ),
                    "eixo_z_local": st.column_config.TextColumn(
                        "z local",
                        help="Direção global (+Z, -Y...) ou vetor (0, 0, 1). Completado por x × y = z se omitido.",
                    ),
                    "rotacao_x_graus": st.column_config.NumberColumn(
                        "Rot. x (°)",
                        format="%.2f",
                        help="Ângulo explícito em graus no PyNiteFEA (vazio = cálculo automático).",
                    ),
                    "E": st.column_config.NumberColumn("E", format="%.4g", default=1_000_000.0),
                    "G": st.column_config.NumberColumn("G", format="%.4g", default=500_000.0),
                    "A": st.column_config.NumberColumn("A", format="%.4g", default=1.0),
                    "Iy": st.column_config.NumberColumn("Iy", format="%.4g", default=1.0),
                    "Iz": st.column_config.NumberColumn("Iz", format="%.4g", default=1.0),
                    "J": st.column_config.NumberColumn("J", format="%.4g", default=1.0),
                    "Rxi": st.column_config.CheckboxColumn("Rxi", help="Rótula de torção no nó i", default=False),
                    "Ryi": st.column_config.CheckboxColumn("Ryi", help="Rótula em y no nó i", default=False),
                    "Rzi": st.column_config.CheckboxColumn("Rzi", help="Rótula em z no nó i", default=False),
                    "Rxj": st.column_config.CheckboxColumn("Rxj", help="Rótula de torção no nó j", default=False),
                    "Ryj": st.column_config.CheckboxColumn("Ryj", help="Rótula em y no nó j", default=False),
                    "Rzj": st.column_config.CheckboxColumn("Rzj", help="Rótula em z no nó j", default=False),
                    "lib_trans": st.column_config.TextColumn(
                        "Lib. Transl.",
                        help="Opcional: liberações translacionais (ex.: Dxi, Dxj).",
                    ),
                },
                **_stretch_kw(st.data_editor),
            )

        with tab_apoios:
            if is_truss_mode:
                st.caption(f"Marque as translações restringidas no plano **{active_plane}** (restrições fora do plano são aplicadas automaticamente).")
                apoios_order = ["no", "DX", "DY", "descricao"] if active_plane == "XY" else ["no", "DX", "DZ", "descricao"]
            else:
                st.caption("Marque os graus de liberdade globais restringidos em cada nó de apoio.")
                apoios_order = None
            edited_apoios = st.data_editor(
                base_dfs["apoios"],
                num_rows="dynamic",
                hide_index=True,
                column_order=apoios_order,
                key=f"ed_apoios_{ver}",
                column_config={
                    "no": st.column_config.TextColumn("Nó"),
                    "DX": st.column_config.CheckboxColumn("DX", default=False),
                    "DY": st.column_config.CheckboxColumn("DY", default=False),
                    "DZ": st.column_config.CheckboxColumn("DZ", default=False),
                    "RX": st.column_config.CheckboxColumn("RX", default=False),
                    "RY": st.column_config.CheckboxColumn("RY", default=False),
                    "RZ": st.column_config.CheckboxColumn("RZ", default=False),
                    "descricao": st.column_config.TextColumn("Descrição"),
                },
                **_stretch_kw(st.data_editor),
            )

        with tab_cargas:
            if is_truss_mode:
                st.markdown(f"**Cargas Nodais no Plano {active_plane}**")
                st.caption("Em treliças 2D, as forças são aplicadas exclusivamente nos nós (sem momentos e sem cargas distribuídas nas barras).")
                cnod_order = ["no", "FX", "FY"] if active_plane == "XY" else ["no", "FX", "FZ"]
            else:
                st.markdown("**Cargas Nodais Globais**")
                cnod_order = None
            edited_cnod = st.data_editor(
                base_dfs["cnod"],
                num_rows="dynamic",
                hide_index=True,
                column_order=cnod_order,
                key=f"ed_cnod_{ver}",
                column_config={
                    "no": st.column_config.TextColumn("Nó"),
                    "FX": st.column_config.NumberColumn(f"FX ({forca_in})", format="%.4g", default=0.0),
                    "FY": st.column_config.NumberColumn(f"FY ({forca_in})", format="%.4g", default=0.0),
                    "FZ": st.column_config.NumberColumn(f"FZ ({forca_in})", format="%.4g", default=0.0),
                    "MX": st.column_config.NumberColumn(f"MX ({forca_in}·{comp_in})", format="%.4g", default=0.0),
                    "MY": st.column_config.NumberColumn(f"MY ({forca_in}·{comp_in})", format="%.4g", default=0.0),
                    "MZ": st.column_config.NumberColumn(f"MZ ({forca_in}·{comp_in})", format="%.4g", default=0.0),
                },
                **_stretch_kw(st.data_editor),
            )

            if is_truss_mode:
                edited_cdist = base_dfs["cdist"].iloc[0:0]
                edited_cconc = base_dfs["cconc"].iloc[0:0]
            else:
                st.markdown("**Cargas Distribuídas nas Barras**")
                st.caption(
                    "Direções maiúsculas (`FX, FY, FZ`) referem-se aos eixos globais; minúsculas (`Fx, Fy, Fz`) aos eixos locais da barra. "
                    "Deixe `x1` e `x2` vazios para aplicar em toda a barra `[0, L]`."
                )
                edited_cdist = st.data_editor(
                    base_dfs["cdist"],
                    num_rows="dynamic",
                    hide_index=True,
                    key=f"ed_cdist_{ver}",
                    column_config={
                        "barra": st.column_config.TextColumn("Barra"),
                        "direcao": st.column_config.SelectboxColumn("Direção", options=DIST_LOAD_DIRS, default="FZ"),
                        "w1": st.column_config.NumberColumn(f"w1 ({forca_in}/{comp_in})", format="%.4g", default=0.0),
                        "w2": st.column_config.NumberColumn(f"w2 ({forca_in}/{comp_in})", format="%.4g", default=0.0),
                        "x1": st.column_config.NumberColumn(f"x1 ({comp_in})", format="%.4g"),
                        "x2": st.column_config.NumberColumn(f"x2 ({comp_in})", format="%.4g"),
                    },
                    **_stretch_kw(st.data_editor),
                )

                st.markdown("**Cargas Concentradas no Vão das Barras (opcional)**")
                edited_cconc = st.data_editor(
                    base_dfs["cconc"],
                    num_rows="dynamic",
                    hide_index=True,
                    key=f"ed_cconc_{ver}",
                    column_config={
                        "barra": st.column_config.TextColumn("Barra"),
                        "direcao": st.column_config.SelectboxColumn("Direção", options=PT_LOAD_DIRS, default="FZ"),
                        "valor": st.column_config.NumberColumn(f"Valor ({forca_in} ou {forca_in}·{comp_in})", format="%.4g", default=0.0),
                        "x": st.column_config.NumberColumn(f"x ({comp_in})", format="%.4g", default=0.0),
                    },
                    **_stretch_kw(st.data_editor),
                )

    # =========================================================================
    # MONTAGEM DO JSON ATUAL, DOWNLOAD E VALIDAÇÃO
    # =========================================================================
    try:
        current_data = tables_to_dict(
            current_meta,
            edited_nos,
            edited_barras,
            edited_apoios,
            edited_cnod,
            edited_cdist,
            edited_cconc,
        )
    except ValueError as exc:
        st.error(f"Erro nos dados de entrada: {exc}")
        return

    json_str = json.dumps(current_data, indent=2, ensure_ascii=False)
    safe_fname = re.sub(r"[^a-zA-Z0-9_.-]+", "_", current_data["nome"]).strip("_") or "estrutura"

    with download_placeholder.container():
        st.download_button(
            "⬇️ Exportar estrutura atual (.json)",
            data=json_str,
            file_name=f"{safe_fname}.json",
            mime="application/json",
            key="sidebar_download_json",
            help="Salva em .json a estrutura editada atualmente nas tabelas.",
            **_stretch_kw(st.download_button),
        )

    with tab_json:
        st.download_button(
            "⬇️ Baixar este JSON",
            data=json_str,
            file_name=f"{safe_fname}.json",
            mime="application/json",
            key="tab_download_json",
        )
        st.code(json_str, language="json")

    val_errors = validate_structure_data(current_data)
    if val_errors:
        st.error("Corrija os seguintes problemas na entrada antes de calcular:\n\n- " + "\n- ".join(val_errors))
        return

    # =========================================================================
    # EXECUÇÃO DO SOLVER (REAPROVEITANDO INTEGRALMENTE solver.py)
    # =========================================================================
    truss_mode = is_truss_2d(current_data)
    try:
        model, node_coords, rotations_used, axis_sources = build_and_solve_model(current_data)
        results_map: dict[str, MemberResults] = {
            str(b["id"]): build_member_results(
                model, str(b["id"]), rotations_used[str(b["id"])], axis_sources[str(b["id"])], is_truss=truss_mode
            )
            for b in current_data["barras"]
        }
        reactions, sum_F, sum_M = compute_reactions_and_equilibrium(model, current_data, node_coords)
        transfers = [] if truss_mode else compute_corner_transfers(model, results_map, current_data)
    except Exception as exc:
        if truss_mode:
            st.error(
                f"Não foi possível resolver a treliça 2D ({type(exc).__name__}: {exc}).\n\n"
                "Verifique se os apoios no plano impedem translações e rotações de corpo rígido (mínimo 3 restrições não concorrentes/paralelas) "
                "e se a malha triangular é cinematicamente estável."
            )
            preview = build_geometric_preview_data(current_data)
            if preview is not None:
                p_coords, p_results = preview
                st.subheader("1. Pré-visualização Geométrica da Treliça 2D (Corrija apoios/barras acima)")
                fig_preview = build_truss_model_figure(current_data, p_coords, p_results)
                st.plotly_chart(fig_preview, key="preview_truss_2d", **_stretch_kw(st.plotly_chart))
        else:
            st.error(
                f"Não foi possível resolver o sistema estrutural ({type(exc).__name__}: {exc}).\n\n"
                "Verifique se a estrutura não é hipostática (apoios insuficientes), se não há barra com "
                "giro axial livre (`Rxi` e `Rxj` simultaneamente marcados) ou se os eixos locais formam um triedro dextrógiro."
            )
            preview = build_geometric_preview_data(current_data)
            if preview is not None:
                p_coords, p_results = preview
                st.subheader("1. Pré-visualização Geométrica do Modelo 3D (Corrija apoios/eixos acima)")
                fig_preview = build_structure_3d_figure(None, current_data, p_coords, p_results)  # type: ignore[arg-type]
                st.plotly_chart(fig_preview, key="preview_3d", **_stretch_kw(st.plotly_chart))
        return

    uF = current_data["unidades"].get("forca", "kN")
    uL = current_data["unidades"].get("comprimento", "m")
    uM = f"{uF}·{uL}"

    if truss_mode:
        plane = detect_truss_plane(current_data)
        in_dofs = ("DX", "DY") if plane == "XY" else ("DX", "DZ")

        # =====================================================================
        # TRELIÇA 2D — 1. RESUMO DA GEOMETRIA E MODELO 2D (SEM DEFORMAÇÕES)
        # =====================================================================
        st.header(f"1. Modelo da Treliça 2D (Plano {plane})")
        st.info("Confira nós, sentido `i → j` das barras, apoios no plano e cargas nodais aplicadas.")
        fig_truss_model = build_truss_model_figure(current_data, node_coords, results_map)
        st.plotly_chart(fig_truss_model, key="truss_model_2d", **_stretch_kw(st.plotly_chart))

        with st.expander("🧭 Resumo Geométrico das Barras (i → j)", expanded=False):
            truss_geom_rows = [
                {
                    "Barra": res.member_id,
                    "Sentido (i → j)": f"{res.node_i} → {res.node_j}",
                    f"L ({uL})": round(res.length, 4),
                    "Direção x_loc (i → j)": vec_str(res.x_loc, 3),
                }
                for res in results_map.values()
            ]
            st.dataframe(pd.DataFrame(truss_geom_rows), hide_index=True, **_stretch_kw(st.dataframe))

        # =====================================================================
        # TRELIÇA 2D — 2. REAÇÕES DE APOIO E EQUILÍBRIO GLOBAL
        # =====================================================================
        st.header("2. Reações de Apoio e Prova de Equilíbrio Global")
        ok_eq = float(np.linalg.norm(sum_F)) < 1e-5 and float(np.linalg.norm(sum_M)) < 1e-5
        eq_msg = (
            f"Equilíbrio Global Verificado (em relação à origem global O) — "
            f"ΣFx = {clean_val(sum_F[0]):+.3e} {uF} | "
            f"ΣFy = {clean_val(sum_F[1]):+.3e} {uF} | "
            f"ΣFz = {clean_val(sum_F[2]):+.3e} {uF} | "
            f"ΣMx = {clean_val(sum_M[0]):+.3e} {uM} | "
            f"ΣMy = {clean_val(sum_M[1]):+.3e} {uM} | "
            f"ΣMz = {clean_val(sum_M[2]):+.3e} {uM}"
        )
        if ok_eq:
            st.success(f"✅ {eq_msg}")
        else:
            st.error(f"⚠️ Resíduo de equilíbrio detectado: {eq_msg}")

        c_eq1, c_eq2, c_eq3, c_eq4, c_eq5, c_eq6 = st.columns(6)
        c_eq1.metric(f"ΣFx ({uF})", f"{clean_val(sum_F[0]):.2e}")
        c_eq2.metric(f"ΣFy ({uF})", f"{clean_val(sum_F[1]):.2e}")
        c_eq3.metric(f"ΣFz ({uF})", f"{clean_val(sum_F[2]):.2e}")
        c_eq4.metric(f"ΣMx ({uM})", f"{clean_val(sum_M[0]):.2e}")
        c_eq5.metric(f"ΣMy ({uM})", f"{clean_val(sum_M[1]):.2e}")
        c_eq6.metric(f"ΣMz ({uM})", f"{clean_val(sum_M[2]):.2e}")

        truss_sup_map = {
            str(ap["no"]): ", ".join(d for d in in_dofs if ap.get(d, False))
            for ap in current_data["apoios"]
        }
        truss_rxn_rows = [
            {
                "Nó": nid,
                "Restrições no plano": truss_sup_map.get(nid, ""),
                f"Rx ({uF})": round(rxn["FX"], 4),
                f"Ry ({uF})": round(rxn["FY"], 4),
                f"Rz ({uF})": round(rxn["FZ"], 4),
            }
            for nid, rxn in reactions.items()
        ]
        st.dataframe(pd.DataFrame(truss_rxn_rows), hide_index=True, **_stretch_kw(st.dataframe))

        # =====================================================================
        # TRELIÇA 2D — 3. ESFORÇO NORMAL N (TRAÇÃO + / COMPRESSÃO -)
        # =====================================================================
        st.header("3. Esforço Normal N nas Barras — Tração (+) vs. Compressão (-)")
        fig_truss_n = build_truss_normal_figure(current_data, node_coords, results_map)
        st.plotly_chart(fig_truss_n, key="truss_normal_2d", **_stretch_kw(st.plotly_chart))

        normal_rows = []
        for b in current_data["barras"]:
            res = results_map[str(b["id"])]
            n_val = clean_val(eval_member_effort(res, "N", 0.0))
            normal_rows.append(
                {
                    "Barra": res.member_id,
                    "Sentido (i → j)": f"{res.node_i} → {res.node_j}",
                    f"L ({uL})": round(res.length, 4),
                    f"Esforço Normal N ({uF})": f"{n_val:+.4f}",
                    "Solicitação Axial": classify_axial_force(n_val),
                }
            )
        st.dataframe(pd.DataFrame(normal_rows), hide_index=True, **_stretch_kw(st.dataframe))
        return

    # =========================================================================
    # RESULTADO 1: MODELO 3D INTERATIVO DE VALIDAÇÃO
    # =========================================================================
    st.header("1. Modelo 3D Interativo (Validação Geométrica)")
    st.info(
        "Confira nós, sentidos `i → j`, apoios, vetores de carga e a tríade local no ponto médio de cada barra: "
        "**x (vermelho)**, **y (verde)** e **z (azul)** com `x × y = z`."
    )
    fig_model = build_structure_3d_figure(model, current_data, node_coords, results_map)
    st.plotly_chart(fig_model, key="model_3d", **_stretch_kw(st.plotly_chart))

    with st.expander("🧭 Tabela de Eixos Locais e Comprimentos das Barras", expanded=False):
        axes_rows = [
            {
                "Barra": res.member_id,
                "Sentido (i → j)": f"{res.node_i} → {res.node_j}",
                f"L ({uL})": round(res.length, 4),
                "x_loc": vec_str(res.x_loc, 3),
                "y_loc": vec_str(res.y_loc, 3),
                "z_loc": vec_str(res.z_loc, 3),
                "Rotação PyNite (°)": round(res.rotation_deg, 2),
                "Origem da orientação": res.axis_source,
            }
            for res in results_map.values()
        ]
        st.dataframe(pd.DataFrame(axes_rows), hide_index=True, **_stretch_kw(st.dataframe))

    # =========================================================================
    # RESULTADO 2: REAÇÕES DE APOIO E PROVA DE EQUILÍBRIO GLOBAL
    # =========================================================================
    st.header("2. Reações de Apoio Globais e Prova de Equilíbrio")

    ok_eq = float(np.linalg.norm(sum_F)) < 1e-5 and float(np.linalg.norm(sum_M)) < 1e-5
    eq_msg = (
        f"Equilíbrio Global Verificado (em relação à origem global O) — "
        f"ΣFx = {clean_val(sum_F[0]):+.3e} {uF} | "
        f"ΣFy = {clean_val(sum_F[1]):+.3e} {uF} | "
        f"ΣFz = {clean_val(sum_F[2]):+.3e} {uF} | "
        f"ΣMx = {clean_val(sum_M[0]):+.3e} {uM} | "
        f"ΣMy = {clean_val(sum_M[1]):+.3e} {uM} | "
        f"ΣMz = {clean_val(sum_M[2]):+.3e} {uM}"
    )
    if ok_eq:
        st.success(f"✅ {eq_msg}")
    else:
        st.error(f"⚠️ Resíduo de equilíbrio detectado: {eq_msg}")

    c_eq1, c_eq2, c_eq3, c_eq4, c_eq5, c_eq6 = st.columns(6)
    c_eq1.metric(f"ΣFx ({uF})", f"{clean_val(sum_F[0]):.2e}")
    c_eq2.metric(f"ΣFy ({uF})", f"{clean_val(sum_F[1]):.2e}")
    c_eq3.metric(f"ΣFz ({uF})", f"{clean_val(sum_F[2]):.2e}")
    c_eq4.metric(f"ΣMx ({uM})", f"{clean_val(sum_M[0]):.2e}")
    c_eq5.metric(f"ΣMy ({uM})", f"{clean_val(sum_M[1]):.2e}")
    c_eq6.metric(f"ΣMz ({uM})", f"{clean_val(sum_M[2]):.2e}")

    support_dofs_map = {
        str(ap["no"]): ", ".join(d for d in SUPPORT_DOFS if ap.get(d, False))
        for ap in current_data["apoios"]
    }
    rxn_rows = [
        {
            "Nó": nid,
            "Restrições": support_dofs_map.get(nid, ""),
            f"Rx ({uF})": round(rxn["FX"], 4),
            f"Ry ({uF})": round(rxn["FY"], 4),
            f"Rz ({uF})": round(rxn["FZ"], 4),
            f"Mx ({uM})": round(rxn["MX"], 4),
            f"My ({uM})": round(rxn["MY"], 4),
            f"Mz ({uM})": round(rxn["MZ"], 4),
        }
        for nid, rxn in reactions.items()
    ]
    st.dataframe(pd.DataFrame(rxn_rows), hide_index=True, **_stretch_kw(st.dataframe))

    if transfers:
        with st.expander("🔄 Transferência Vetorial de Momentos nos Nós de Canto", expanded=False):
            for tr in transfers:
                st.markdown(f"**Nó de canto `{tr['no']}`**")
                sum_eq = np.zeros(3)
                tr_rows = []
                for item in tr["barras"]:
                    sum_eq += item["M_glob_no_equilibrio"]
                    tr_rows.append(
                        {
                            "Barra": item["barra"],
                            "Extremidade": item["extremidade"],
                            f"Mt ({uM})": round(item["T"], 4),
                            f"My ({uM})": round(item["My"], 4),
                            f"Mz ({uM})": round(item["Mz"], 4),
                            f"M_global_interno ({uM})": vec_str(item["M_glob_interno"], 3),
                        }
                    )
                st.dataframe(pd.DataFrame(tr_rows), hide_index=True, **_stretch_kw(st.dataframe))
                st.caption(f"Equilíbrio vetorial de momentos no nó `{tr['no']}`: ΣM_nó = {vec_str(sum_eq, 6)} {uM}")

    # =========================================================================
    # RESULTADO 3: DIAGRAMAS 3D INTERATIVOS E EQUAÇÕES ANALÍTICAS POR BARRA
    # =========================================================================
    st.header("3. Diagramas 3D de Esforços Solicitantes e Equações (x ∈ [0, L])")

    pure_grid = is_pure_out_of_plane_grid(current_data, results_map)
    view_mode = st.radio(
        "Modo de exibição dos diagramas",
        options=[
            "Automático",
            "Apenas Grelha (Qy, Mz, Mt)",
            "Todos os 6 Esforços (N, Qy, Qz, Mt, My, Mz)",
            "Esforço Individual",
        ],
        horizontal=True,
        help="No modo Automático, grelhas puras mostram apenas Qy, Mz e Mt; pórticos mostram todos os 6 esforços.",
    )

    if view_mode == "Automático":
        active_efforts = list(GRID_EFFORTS) if pure_grid else [m[0] for m in EFFORTS_META]
    elif view_mode == "Apenas Grelha (Qy, Mz, Mt)":
        active_efforts = list(GRID_EFFORTS)
    elif view_mode == "Todos os 6 Esforços (N, Qy, Qz, Mt, My, Mz)":
        active_efforts = [m[0] for m in EFFORTS_META]
    else:
        chosen_eff = st.selectbox(
            "Selecione o esforço para visualizar em largura total:",
            options=[m[0] for m in EFFORTS_META],
            format_func=lambda k: next(
                f"{EFFORT_DISPLAY_LABELS.get(m[0], m[0])} — {m[1]}" for m in EFFORTS_META if m[0] == k
            ),
        )
        active_efforts = [chosen_eff]

    meta_by_key = {k: (title_txt, unit_kind, is_tension) for k, title_txt, unit_kind, is_tension in EFFORTS_META}

    if len(active_efforts) == 1:
        eff = active_efforts[0]
        title_txt, unit_kind, is_tension = meta_by_key[eff]
        unit = uF if unit_kind == "force" else uM
        fig_d = build_diagram_figure(
            f"{title_txt} ({unit})",
            eff,
            unit,
            current_data,
            node_coords,
            results_map,
            tension_side_plot=is_tension,
        )
        st.plotly_chart(fig_d, key=f"diag_{eff}", **_stretch_kw(st.plotly_chart))
    else:
        for i in range(0, len(active_efforts), 2):
            cols = st.columns(2)
            for col_idx, eff in enumerate(active_efforts[i : i + 2]):
                title_txt, unit_kind, is_tension = meta_by_key[eff]
                unit = uF if unit_kind == "force" else uM
                fig_d = build_diagram_figure(
                    f"{title_txt} ({unit})",
                    eff,
                    unit,
                    current_data,
                    node_coords,
                    results_map,
                    tension_side_plot=is_tension,
                )
                with cols[col_idx]:
                    st.plotly_chart(fig_d, key=f"diag_{eff}", **_stretch_kw(st.plotly_chart))

    st.subheader("📐 Equações Analíticas (x ∈ [0, L]), Extremos e Fibra Tracionada por Barra")
    show_only_grid_effs = active_efforts == list(GRID_EFFORTS)
    table_efforts = list(GRID_EFFORTS) if show_only_grid_effs else [m[0] for m in EFFORTS_META]

    for b in current_data["barras"]:
        res = results_map[str(b["id"])]
        with st.expander(
            f"Barra {res.member_id} ({res.node_i} → {res.node_j} | L = {res.length:.4g} {uL}) — "
            f"Erro equilíbrio interno: {res.equilibrium_error:.2e}",
            expanded=True,
        ):
            st.markdown(
                f"**Eixos locais:** `x = {vec_str(res.x_loc, 3)}`, `y = {vec_str(res.y_loc, 3)}`, `z = {vec_str(res.z_loc, 3)}` "
                f"— *{res.axis_source}*"
            )
            st.markdown(f"- **Fibra tracionada `Mz` (`dMz/dx = +Qy`):** {res.tension_info_Mz}")
            if not show_only_grid_effs:
                st.markdown(f"- **Fibra tracionada `My` (`dMy/dx = +Qz`):** {res.tension_info_My}")

            seg_rows = []
            for seg_idx, seg in enumerate(res.segments, start=1):
                for eff in table_efforts:
                    disp_eff = EFFORT_DISPLAY_LABELS.get(eff, eff)
                    coeffs = getattr(seg, eff)
                    unit = uF if meta_by_key[eff][1] == "force" else uM
                    v_xa = clean_val(poly_eval(coeffs, seg.x_a))
                    v_xb = clean_val(poly_eval(coeffs, seg.x_b))
                    ext_pts = poly_extrema_in_segment(coeffs, seg.x_a, seg.x_b)
                    min_x, min_v = min(ext_pts, key=lambda t: t[1])
                    max_x, max_v = max(ext_pts, key=lambda t: t[1])
                    seg_rows.append(
                        {
                            "Trecho": f"T{seg_idx} [{seg.x_a:.4g}, {seg.x_b:.4g}]",
                            "Esforço": disp_eff,
                            "Equação (x ∈ [xa, xb])": f"{disp_eff}(x) = {poly_format(coeffs)}",
                            "Em x = xa": f"{v_xa:+.4g}",
                            "Em x = xb": f"{v_xb:+.4g}",
                            "Mínimo no trecho": f"{clean_val(min_v):+.4g} (x={min_x:.3g})",
                            "Máximo no trecho": f"{clean_val(max_v):+.4g} (x={max_x:.3g})",
                            "Unidade": unit,
                        }
                    )
            st.dataframe(pd.DataFrame(seg_rows), hide_index=True, **_stretch_kw(st.dataframe))


if __name__ == "__main__":
    main()
