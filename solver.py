#!/usr/bin/env python3
"""
Solver Matricial 3D para Grelhas e Pórticos Espaciais — Padrão EESC-USP (Prof. Humberto Breves Coda)

Uso:
    python solver.py questoes/arquivo.json [--no-open]
"""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import sys
import tempfile
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Evita avisos de cache do matplotlib importado internamente pelo PyNiteFEA em ambientes restritos
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mplconfig_cache"))

import numpy as np
import plotly.graph_objects as go

try:
    from Pynite import FEModel3D
except ImportError:  # pragma: no cover - fallback para versões antigas
    from PyNite import FEModel3D

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


EPS = 1e-9
COMBO_NAME = "Combo 1"
CASE_NAME = "Case 1"

EFFORT_DISPLAY_LABELS = {
    "N": "N",
    "Vy": "Qy",
    "Vz": "Qz",
    "T": "Mt",
    "My": "My",
    "Mz": "Mz",
}
EFFORT_KEY_ALIASES = {
    "Qy": "Vy",
    "Qz": "Vz",
    "Mt": "T",
    "Mx": "T",
}


@dataclass
class PolynomialSegment:
    """Representa um subtrecho [x_a, x_b] com polinômios exatos dos esforços em s = x - x_a ou em x."""

    x_a: float
    x_b: float
    # Coeficientes em potências crescentes de x global da barra: c0 + c1*x + c2*x^2 + c3*x^3
    N: np.ndarray
    Vy: np.ndarray
    Vz: np.ndarray
    T: np.ndarray
    My: np.ndarray
    Mz: np.ndarray


@dataclass
class MemberResults:
    """Resultados completos de uma barra no padrão EESC-USP."""

    member_id: str
    node_i: str
    node_j: str
    length: float
    x_loc: np.ndarray
    y_loc: np.ndarray
    z_loc: np.ndarray
    rotation_deg: float
    f_local_ends: np.ndarray  # 12x1 vindo do PyNiteFEA
    axis_source: str = ""
    segments: list[PolynomialSegment] = field(default_factory=list)
    deflection_samples: dict[str, np.ndarray] = field(default_factory=dict)
    tension_info_Mz: str = ""
    tension_info_My: str = ""
    equilibrium_error: float = 0.0


def clean_val(v: float, tol: float = 1e-8) -> float:
    return 0.0 if abs(v) < tol else float(v)


def is_truss_2d(data: dict[str, Any]) -> bool:
    return str(data.get("tipo", "")).strip().lower() == "trelica_2d"


def classify_axial_force(n_val: float, tol: float = 1e-6) -> str:
    if n_val > tol:
        return "TRAÇÃO (+)"
    if n_val < -tol:
        return "COMPRESSÃO (-)"
    return "NULO (0)"


def detect_truss_plane(data: dict[str, Any]) -> str:
    """Valida e identifica o plano ('XY' ou 'XZ') de uma treliça 2D, bem como restrições de carregamento."""
    nos = data.get("nos", [])
    if not nos:
        return "XY"

    ys = [float(n["y"]) for n in nos]
    zs = [float(n["z"]) for n in nos]
    span_y = max(ys) - min(ys)
    span_z = max(zs) - min(zs)

    plano_raw = data.get("plano")
    if plano_raw is not None:
        plane = str(plano_raw).strip().upper()
        if plane not in ("XY", "XZ"):
            raise ValueError(f"Plano inválido para trelica_2d: {plano_raw!r}. Use 'XY' ou 'XZ'.")
    else:
        eixo_v = str(data.get("eixo_vertical") or "").strip().upper().lstrip("+-")
        if span_z <= 1e-6 and (span_y > 1e-6 or eixo_v != "Z"):
            plane = "XY"
        elif span_y <= 1e-6 and (span_z > 1e-6 or eixo_v == "Z"):
            plane = "XZ"
        else:
            raise ValueError(
                "Em trelica_2d, todos os nós devem pertencer ao plano XY (Z constante) ou ao plano XZ (Y constante)."
            )

    if plane == "XY" and span_z > 1e-6:
        raise ValueError("Em trelica_2d no plano XY, todas as coordenadas Z dos nós devem ser iguais.")
    if plane == "XZ" and span_y > 1e-6:
        raise ValueError("Em trelica_2d no plano XZ, todas as coordenadas Y dos nós devem ser iguais.")

    if data.get("cargas_concentradas_barra") or data.get("cargas_distribuidas_barra"):
        raise ValueError("Em trelica_2d, as cargas devem ser aplicadas exclusivamente nos nós.")

    for no, direction, _val in expand_nodal_loads(data.get("cargas_nodais", [])):
        if direction.startswith("M"):
            raise ValueError(f"Em trelica_2d, momentos nodais não são permitidos (nó '{no}', carga '{direction}').")
        if plane == "XY" and direction == "FZ":
            raise ValueError(f"Em trelica_2d no plano XY, carga FZ fora do plano não é permitida (nó '{no}').")
        if plane == "XZ" and direction == "FY":
            raise ValueError(f"Em trelica_2d no plano XZ, carga FY fora do plano não é permitida (nó '{no}').")

    return plane


def unit_vec(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ValueError("Vetor nulo não pode ser normalizado.")
    return v / n


def vec_str(v: np.ndarray, decimals: int = 4) -> str:
    vals = [clean_val(float(c)) for c in v]
    fmt = f"{{:.{decimals}f}}"
    return "(" + ", ".join(fmt.format(c) for c in vals) + ")"


def global_axis_label(vec: np.ndarray) -> str:
    """Descreve a direção aproximada de um vetor unitário nos eixos globais (X, Y, Z)."""
    names = ["X", "Y", "Z"]
    parts = []
    for idx, comp in enumerate(vec):
        if abs(comp) > 0.25:
            sign = "+" if comp > 0 else "-"
            if abs(abs(comp) - 1.0) < 1e-3:
                parts.append(f"{sign}{names[idx]}")
            else:
                parts.append(f"{comp:+.3f}{names[idx]}")
    return " ".join(parts) if parts else "0"


def parse_direction_vector(val: Any) -> np.ndarray | None:
    """Converte string ('Z', '+Z', '-Y', etc.) ou vetor [x, y, z] em vetor unitário 3D."""
    if val is None:
        return None
    if isinstance(val, (list, tuple, np.ndarray)):
        return unit_vec(np.array(val, dtype=float))
    s = str(val).strip().upper()
    mapping = {
        "X": [1.0, 0.0, 0.0],
        "+X": [1.0, 0.0, 0.0],
        "-X": [-1.0, 0.0, 0.0],
        "Y": [0.0, 1.0, 0.0],
        "+Y": [0.0, 1.0, 0.0],
        "-Y": [0.0, -1.0, 0.0],
        "Z": [0.0, 0.0, 1.0],
        "+Z": [0.0, 0.0, 1.0],
        "-Z": [0.0, 0.0, -1.0],
    }
    if s not in mapping:
        raise ValueError(f"Direção/eixo vertical inválido: {val!r}. Use X/Y/Z (com +/- opcional) ou [vx, vy, vz].")
    return np.array(mapping[s], dtype=float)


def compute_desired_local_axes(
    p_i: np.ndarray,
    p_j: np.ndarray,
    eixo_vertical: Any = None,
    eixos_locais: dict[str, Any] | None = None,
    vetor_y_local: list[float] | None = None,
    vetor_z_local: list[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """
    Calcula o triedro dextrógiro (x_loc, y_loc, z_loc) para a barra, garantindo x_loc de i -> j e x_loc × y_loc = z_loc.

    Ordem de prioridade:
      1) Eixos locais explícitos da barra na questão (`eixos_locais` com `y` e/ou `z`, `vetor_y_local`, `vetor_z_local`).
      2) `eixo_vertical` explicitamente declarado na questão (sem fixar Z como padrão).
      3) Orientação automática padrão do PyNiteFEA (+Y vertical) caso nenhum dos anteriores seja informado.
    """
    x_loc = unit_vec(p_j - p_i)

    y_raw = eixos_locais.get("y") if isinstance(eixos_locais, dict) else None
    z_raw = eixos_locais.get("z") if isinstance(eixos_locais, dict) else None
    if y_raw is None:
        y_raw = vetor_y_local
    if z_raw is None:
        z_raw = vetor_z_local

    # Prioridade 1: Eixos locais explícitos da questão
    if y_raw is not None and z_raw is not None:
        vy = np.array(y_raw, dtype=float)
        vz = np.array(z_raw, dtype=float)
        y_proj = vy - np.dot(vy, x_loc) * x_loc
        z_proj = vz - np.dot(vz, x_loc) * x_loc
        if np.linalg.norm(y_proj) < 1e-8 or np.linalg.norm(z_proj) < 1e-8:
            raise ValueError("Eixos locais y/z informados são paralelos ao eixo longitudinal x da barra.")
        y_loc = unit_vec(y_proj)
        z_given = unit_vec(z_proj)
        z_dextro = unit_vec(np.cross(x_loc, y_loc))
        if not np.allclose(z_dextro, z_given, atol=1e-3):
            raise ValueError(
                f"Os eixos locais informados (y={y_raw}, z={z_raw}) não formam um triedro dextrógiro "
                f"(x × y = {z_dextro.round(4).tolist()} != z informado {z_given.round(4).tolist()})."
            )
        return x_loc, y_loc, z_dextro, "Explícito na questão (y e z informados)"

    if y_raw is not None:
        vy = np.array(y_raw, dtype=float)
        y_proj = vy - np.dot(vy, x_loc) * x_loc
        if np.linalg.norm(y_proj) < 1e-8:
            raise ValueError("Eixo local y informado é paralelo ao eixo longitudinal x da barra.")
        y_loc = unit_vec(y_proj)
        z_loc = unit_vec(np.cross(x_loc, y_loc))
        return x_loc, y_loc, z_loc, "Explícito na questão (y informado; z = x × y)"

    if z_raw is not None:
        vz = np.array(z_raw, dtype=float)
        z_proj = vz - np.dot(vz, x_loc) * x_loc
        if np.linalg.norm(z_proj) < 1e-8:
            raise ValueError("Eixo local z informado é paralelo ao eixo longitudinal x da barra.")
        z_loc = unit_vec(z_proj)
        y_loc = unit_vec(np.cross(z_loc, x_loc))
        return x_loc, y_loc, z_loc, "Explícito na questão (z informado; y = z × x)"

    # Prioridade 2: eixo_vertical global informado na questão (sem assumir Z por padrão)
    up_vec = parse_direction_vector(eixo_vertical)
    if up_vec is not None:
        if abs(abs(float(np.dot(x_loc, up_vec))) - 1.0) < 1e-6:
            # Barra paralela ao eixo vertical da questão: escolhe eixo horizontal consistente para y_loc
            candidates = [np.array([0.0, 1.0, 0.0]), np.array([-1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])]
            y_ref = next(c for c in candidates if np.linalg.norm(np.cross(x_loc, c)) > 1e-6)
            y_loc = unit_vec(y_ref - np.dot(y_ref, x_loc) * x_loc)
        else:
            y_loc = unit_vec(up_vec - np.dot(up_vec, x_loc) * x_loc)
        z_loc = unit_vec(np.cross(x_loc, y_loc))
        return x_loc, y_loc, z_loc, f"Via eixo_vertical={eixo_vertical} da questão (sem eixo local explícito)"

    # Prioridade 3: Fallback nativo do PyNiteFEA quando nada foi especificado
    x_def, y_def, z_def = pynite_default_axes(p_i, p_j)
    return x_def, y_def, z_def, "Padrão automático PyNite (+Y) — nenhum eixo local ou vertical informado"


def pynite_default_axes(p_i: np.ndarray, p_j: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Replica exatamente a orientação padrão (rotation=0) do Member3D.T() do PyNiteFEA."""
    xi, yi, zi = p_i
    xj, yj, zj = p_j
    L = float(np.linalg.norm(p_j - p_i))
    x = np.array([(xj - xi) / L, (yj - yi) / L, (zj - zi) / L], dtype=float)

    if math.isclose(xi, xj) and math.isclose(zi, zj):
        if yj > yi:
            y = np.array([-1.0, 0.0, 0.0])
        else:
            y = np.array([1.0, 0.0, 0.0])
        z = np.array([0.0, 0.0, 1.0])
    elif math.isclose(yi, yj):
        y = np.array([0.0, 1.0, 0.0])
        z = unit_vec(np.cross(x, y))
    else:
        proj = np.array([xj - xi, 0.0, zj - zi], dtype=float)
        if yj > yi:
            z = np.cross(proj, x)
        else:
            z = np.cross(x, proj)
        z = unit_vec(z)
        y = unit_vec(np.cross(z, x))

    return x, y, z


def compute_pynite_rotation_deg(
    p_i: np.ndarray,
    p_j: np.ndarray,
    eixo_vertical: Any = None,
    rotacao_x_graus: float | None = None,
    eixos_locais: dict[str, Any] | None = None,
    vetor_y_local: list[float] | None = None,
    vetor_z_local: list[float] | None = None,
) -> tuple[float, str]:
    """
    Calcula o ângulo `rotation` (em graus) a passar para `model.add_member(...)`
    de forma que `member.T()[:3, :3]` coincida com o triedro desejado.
    """
    if rotacao_x_graus is not None:
        return float(rotacao_x_graus), f"Explícito na questão (rotacao_x_graus={float(rotacao_x_graus):.2f}°)"

    _, y_def, _ = pynite_default_axes(p_i, p_j)
    x_des, y_des, _, axis_source = compute_desired_local_axes(
        p_i,
        p_j,
        eixo_vertical=eixo_vertical,
        eixos_locais=eixos_locais,
        vetor_y_local=vetor_y_local,
        vetor_z_local=vetor_z_local,
    )

    cos_t = float(np.clip(np.dot(y_def, y_des), -1.0, 1.0))
    sin_t = float(np.dot(x_des, np.cross(y_def, y_des)))
    theta_deg = math.degrees(math.atan2(sin_t, cos_t))
    return clean_val(theta_deg, tol=1e-10), axis_source


def parse_input_json(json_path: Path) -> dict[str, Any]:
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    # Normaliza lista de nós caso venha como dicionário {"A": [x, y, z]}
    nos_raw = data.get("nos", [])
    if isinstance(nos_raw, dict):
        nos_norm = []
        for nid, coords in nos_raw.items():
            nos_norm.append({"id": str(nid), "x": float(coords[0]), "y": float(coords[1]), "z": float(coords[2])})
        data["nos"] = nos_norm
    else:
        for n in nos_raw:
            n["id"] = str(n["id"])
            n["x"] = float(n["x"])
            n["y"] = float(n["y"])
            n["z"] = float(n["z"])

    data.setdefault("nome", json_path.stem)
    data.setdefault("titulo", data["nome"])
    data.setdefault("tipo", "portico_espacial")
    data.setdefault("eixo_vertical", None)
    data.setdefault("unidades", {"forca": "kN", "comprimento": "m"})
    data.setdefault("materiais", {"padrao": {"E": 1_000_000.0, "G": 500_000.0, "nu": 0.25, "rho": 0.0}})
    data.setdefault("secoes", {"padrao": {"A": 1.0, "Iy": 1.0, "Iz": 1.0, "J": 1.0}})
    data.setdefault("apoios", [])
    data.setdefault("cargas_nodais", [])
    data.setdefault("cargas_concentradas_barra", [])
    data.setdefault("cargas_distribuidas_barra", [])
    return data


def normalize_releases(rotulas: dict[str, bool] | list[str] | None) -> dict[str, bool]:
    """Converte definições flexíveis de rótulas para o padrão def_releases do PyNiteFEA."""
    keys = ["Dxi", "Dyi", "Dzi", "Rxi", "Ryi", "Rzi", "Dxj", "Dyj", "Dzj", "Rxj", "Ryj", "Rzj"]
    out = {k: False for k in keys}
    if not rotulas:
        return out

    key_map = {k.lower(): k for k in keys}
    # Aliases comuns com underscore: rx_i -> Rxi, ry_j -> Ryj, etc.
    for k in keys:
        alias = k[:2].lower() + "_" + k[2].lower()
        key_map[alias] = k

    if isinstance(rotulas, list):
        for item in rotulas:
            norm = key_map.get(str(item).strip().lower())
            if norm:
                out[norm] = True
    elif isinstance(rotulas, dict):
        for item, val in rotulas.items():
            norm = key_map.get(str(item).strip().lower())
            if norm:
                out[norm] = bool(val)
    return out


def expand_nodal_loads(cargas_nodais: list[dict[str, Any]]) -> list[tuple[str, str, float]]:
    """Retorna lista de (no, direcao, valor) com todas as cargas nodais não nulas."""
    result: list[tuple[str, str, float]] = []
    for c in cargas_nodais:
        no = str(c["no"])
        if "direcao" in c and "valor" in c:
            val = float(c["valor"])
            if abs(val) > EPS:
                result.append((no, str(c["direcao"]).upper(), val))
        else:
            for d in ("FX", "FY", "FZ", "MX", "MY", "MZ"):
                val = float(c.get(d, c.get(d.lower(), 0.0)) or 0.0)
                if abs(val) > EPS:
                    result.append((no, d, val))
    return result


def build_and_solve_model(
    data: dict[str, Any],
) -> tuple[FEModel3D, dict[str, np.ndarray], dict[str, float], dict[str, str]]:
    """Monta e resolve o FEModel3D a partir do dicionário JSON normalizado."""
    model = FEModel3D()

    node_coords: dict[str, np.ndarray] = {}
    for n in data["nos"]:
        nid = str(n["id"])
        model.add_node(nid, float(n["x"]), float(n["y"]), float(n["z"]))
        node_coords[nid] = np.array([float(n["x"]), float(n["y"]), float(n["z"])], dtype=float)

    for mat_name, mat in data["materiais"].items():
        E = float(mat["E"])
        nu = float(mat.get("nu", 0.25))
        G = float(mat.get("G", E / (2.0 * (1.0 + nu))))
        rho = float(mat.get("rho", 0.0))
        model.add_material(mat_name, E, G, nu, rho)

    for sec_name, sec in data["secoes"].items():
        model.add_section(
            sec_name,
            float(sec.get("A", 1.0)),
            float(sec.get("Iy", 1.0)),
            float(sec.get("Iz", 1.0)),
            float(sec.get("J", 1.0)),
        )

    default_mat = next(iter(data["materiais"].keys()))
    default_sec = next(iter(data["secoes"].keys()))
    eixo_vertical = data.get("eixo_vertical")

    rotations_used: dict[str, float] = {}
    axis_sources: dict[str, str] = {}
    truss_2d = is_truss_2d(data)
    truss_plane = detect_truss_plane(data) if truss_2d else None

    for b in data["barras"]:
        bid = str(b["id"])
        ni = str(b["no_i"])
        nj = str(b["no_j"])
        mat_name = str(b.get("material", default_mat))
        sec_name = str(b.get("secao", default_sec))
        rot_deg, ax_src = compute_pynite_rotation_deg(
            node_coords[ni],
            node_coords[nj],
            eixo_vertical=eixo_vertical,
            rotacao_x_graus=b.get("rotacao_x_graus"),
            eixos_locais=b.get("eixos_locais"),
            vetor_y_local=b.get("vetor_y_local"),
            vetor_z_local=b.get("vetor_z_local"),
        )
        rotations_used[bid] = rot_deg
        axis_sources[bid] = ax_src
        model.add_member(bid, ni, nj, mat_name, sec_name, rotation=rot_deg)

        if truss_2d:
            # Barras de treliça 2D: bi-rotuladas na flexão (apenas esforço axial N)
            model.def_releases(bid, Ryi=True, Rzi=True, Ryj=True, Rzj=True)
        else:
            rel = normalize_releases(b.get("rotulas"))
            if any(rel.values()):
                model.def_releases(bid, **rel)

    if truss_2d:
        out_dof = "DZ" if truss_plane == "XY" else "DY"
        sup_map = {str(ap["no"]): ap for ap in data["apoios"]}
        for n in data["nos"]:
            nid = str(n["id"])
            ap = sup_map.get(nid, {})
            model.def_support(
                nid,
                support_DX=bool(ap.get("DX", False)),
                support_DY=True if out_dof == "DY" else bool(ap.get("DY", False)),
                support_DZ=True if out_dof == "DZ" else bool(ap.get("DZ", False)),
                support_RX=True,
                support_RY=True,
                support_RZ=True,
            )
    else:
        for ap in data["apoios"]:
            model.def_support(
                str(ap["no"]),
                support_DX=bool(ap.get("DX", False)),
                support_DY=bool(ap.get("DY", False)),
                support_DZ=bool(ap.get("DZ", False)),
                support_RX=bool(ap.get("RX", False)),
                support_RY=bool(ap.get("RY", False)),
                support_RZ=bool(ap.get("RZ", False)),
            )

    for no, direction, val in expand_nodal_loads(data["cargas_nodais"]):
        model.add_node_load(no, direction, val, case=CASE_NAME)

    for pt in data["cargas_concentradas_barra"]:
        bid = str(pt["barra"])
        direction = str(pt["direcao"])
        val = float(pt["valor"])
        x_pos = float(pt["x"])
        if abs(val) > EPS:
            model.add_member_pt_load(bid, direction, val, x_pos, case=CASE_NAME)

    for dist in data["cargas_distribuidas_barra"]:
        bid = str(dist["barra"])
        direction = str(dist["direcao"])
        w1 = float(dist["w1"])
        w2 = float(dist.get("w2", w1))
        x1 = dist.get("x1")
        x2 = dist.get("x2")
        model.add_member_dist_load(
            bid,
            direction,
            w1,
            w2,
            x1=None if x1 is None else float(x1),
            x2=None if x2 is None else float(x2),
            case=CASE_NAME,
        )

    model.analyze(check_statics=False)
    return model, node_coords, rotations_used, axis_sources


def load_to_local_components(
    direction: str, value: float, R: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Converte uma carga (força ou momento) na direção global ou local para vetores
    (F_local, M_local) no referencial da barra: R = T[:3, :3] tem linhas [x_loc, y_loc, z_loc].
    """
    f_loc = np.zeros(3, dtype=float)
    m_loc = np.zeros(3, dtype=float)
    idx_map = {"x": 0, "y": 1, "z": 2}
    kind = direction[0].upper()  # F ou M
    axis = direction[1]  # X/Y/Z global ou x/y/z local

    if axis in ("X", "Y", "Z"):  # Global
        vec_glob = np.zeros(3, dtype=float)
        vec_glob[idx_map[axis.lower()]] = value
        vec_loc = R @ vec_glob
    elif axis in ("x", "y", "z"):  # Local
        vec_loc = np.zeros(3, dtype=float)
        vec_loc[idx_map[axis]] = value
    else:
        raise ValueError(f"Direção de carga inválida: {direction}")

    if kind == "F":
        f_loc = vec_loc
    elif kind == "M":
        m_loc = vec_loc
    else:
        raise ValueError(f"Tipo de carga inválido: {direction}")
    return f_loc, m_loc


def integrate_linear_load_poly(w1: float, w2: float, x1: float, x2: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Para carga distribuída linear w(x) = a + b*x em [x1, x2], retorna os polinômios (em potências de x):
    1) P_F(x) = int_{x1}^{x} w(s) ds   (grau 2: [c0, c1, c2, 0])
    2) P_M(x) = int_{x1}^{x} (x - s) * w(s) ds  (grau 3: [d0, d1, d2, d3])
       Note que d(P_M)/dx = P_F(x)!
    """
    dx = x2 - x1
    b = (w2 - w1) / dx
    a = w1 - b * x1

    # P_F(x) = (a*x + 0.5*b*x^2) - (a*x1 + 0.5*b*x1^2)
    c0 = -(a * x1 + 0.5 * b * x1**2)
    c1 = a
    c2 = 0.5 * b
    p_f = np.array([c0, c1, c2, 0.0], dtype=float)

    # P_M(x) = int_{x1}^{x} P_F(u) du = [c0*u + 0.5*c1*u^2 + (1/3)*c2*u^3]_{x1}^{x}
    val_x1 = c0 * x1 + 0.5 * c1 * x1**2 + (1.0 / 3.0) * c2 * x1**3
    p_m = np.array([-val_x1, c0, 0.5 * c1, (1.0 / 3.0) * c2], dtype=float)
    return p_f, p_m


def poly_eval(coeffs: np.ndarray, x: float) -> float:
    return float(coeffs[0] + coeffs[1] * x + coeffs[2] * x**2 + coeffs[3] * x**3)


def poly_format(coeffs: np.ndarray, tol: float = 1e-7) -> str:
    """Formata polinômio em potências crescentes de x no estilo limpo de prova."""
    terms: list[str] = []
    # Ordem decrescente de potência (x^3, x^2, x, const)
    powers = [(3, "x³"), (2, "x²"), (1, "x"), (0, "")]
    for p, sym in powers:
        c = coeffs[p]
        if abs(c) < tol:
            continue
        sign = "+" if c > 0 else "-"
        mag = abs(c)
        if p == 0:
            val_str = f"{mag:.4g}"
        elif abs(mag - 1.0) < 1e-6:
            val_str = sym
        else:
            val_str = f"{mag:.4g}·{sym}"
        if not terms:
            terms.append(val_str if sign == "+" else f"-{val_str}")
        else:
            terms.append(f" {sign} {val_str}")
    return "".join(terms) if terms else "0"


def poly_extrema_in_segment(coeffs: np.ndarray, xa: float, xb: float) -> list[tuple[float, float]]:
    """Retorna pontos candidatos a máximo/mínimo (extremos e pontos críticos dP/dx = 0) em [xa, xb]."""
    pts = [xa, xb]
    # dP/dx = c1 + 2*c2*x + 3*c3*x^2 = 0
    a = 3.0 * coeffs[3]
    b = 2.0 * coeffs[2]
    c = coeffs[1]
    if abs(a) > 1e-12:
        disc = b * b - 4.0 * a * c
        if disc >= 0.0:
            sq = math.sqrt(disc)
            for xr in ((-b - sq) / (2.0 * a), (-b + sq) / (2.0 * a)):
                if xa + 1e-9 < xr < xb - 1e-9:
                    pts.append(xr)
    elif abs(b) > 1e-12:
        xr = -c / b
        if xa + 1e-9 < xr < xb - 1e-9:
            pts.append(xr)
    return [(x, poly_eval(coeffs, x)) for x in pts]


def build_member_results(
    model: FEModel3D,
    member_id: str,
    rot_deg: float,
    axis_source: str = "",
    is_truss: bool = False,
) -> MemberResults:
    """
    Constrói as equações analíticas exatas por subtrecho [xa, xb] a partir de `member.f(COMBO_NAME)`
    e das cargas aplicadas na barra, seguindo rigorosamente a convenção EESC-USP / Coda.
    """
    mem = model.members[member_id]
    L = float(mem.L())
    T_mat = np.array(mem.T(), dtype=float)
    R = T_mat[0:3, 0:3]
    x_loc, y_loc, z_loc = R[0].copy(), R[1].copy(), R[2].copy()

    # Validação dextrógira obrigatória: x × y = z
    if not np.allclose(np.cross(x_loc, y_loc), z_loc, atol=1e-6):
        raise RuntimeError(f"Triedro não dextrógiro detectado na barra {member_id}!")

    f_ends = np.array(mem.f(COMBO_NAME), dtype=float).reshape(12)
    f0 = f_ends[0:3]  # Força que a estrutura aplica na extremidade i (x=0)
    m0 = f_ends[3:6]  # Momento que a estrutura aplica na extremidade i (x=0)
    fL = f_ends[6:9]
    mL = f_ends[9:12]

    # Coleta eventos (breakpoints) ao longo de [0, L]
    pts_local: list[tuple[float, np.ndarray, np.ndarray]] = []
    for direction, P, x_pt, _case in mem.PtLoads:
        fl, ml = load_to_local_components(direction, float(P), R)
        pts_local.append((float(x_pt), fl, ml))

    dists_local: list[tuple[float, float, np.ndarray]] = []
    for direction, w1, w2, x1, x2, _case, _sw in mem.DistLoads:
        fl1, _ = load_to_local_components(direction, float(w1), R)
        fl2, _ = load_to_local_components(direction, float(w2), R)
        dists_local.append((float(x1), float(x2), np.vstack([fl1, fl2])))  # 2x3

    breaks = {0.0, L}
    for x_pt, _, _ in pts_local:
        breaks.add(round(x_pt, 9))
    for x1, x2, _ in dists_local:
        breaks.add(round(x1, 9))
        breaks.add(round(x2, 9))
    sorted_breaks = sorted(b for b in breaks if -1e-9 <= b <= L + 1e-9)

    segments: list[PolynomialSegment] = []
    for k in range(len(sorted_breaks) - 1):
        xa, xb = sorted_breaks[k], sorted_breaks[k + 1]
        if xb - xa < 1e-9:
            continue
        x_mid = 0.5 * (xa + xb)

        # Equilíbrio do corte [0, x] na face +x:
        # F_esq(x) = f0 + soma cargas até x;  R_int(x) = -F_esq(x)
        # Vetor braço do ponto de corte x até o ponto de aplicação s é r = (s - x, 0, 0).
        # M_esq_em_x(x) = m0 + [(-x, 0, 0) × f0] + soma [(s - x, 0, 0) × F(s)];  M_int(x) = -M_esq_em_x(x)
        # Cada componente é um polinômio em x de grau <= 3: [c0, c1, c2, c3]
        F_esq = np.zeros((3, 4), dtype=float)
        M_esq = np.zeros((3, 4), dtype=float)

        # Contribuição de f0 e m0 em s = 0: (-x, 0, 0) × f0 = (0, +x*f0[2], -x*f0[1])
        F_esq[:, 0] += f0
        M_esq[:, 0] += m0
        M_esq[1, 1] += +f0[2]
        M_esq[2, 1] += -f0[1]

        # Cargas concentradas com x_pt <= xa (atuam no trecho (xa, xb))
        for x_pt, fl, ml in pts_local:
            if x_pt <= xa + 1e-9:
                F_esq[:, 0] += fl
                M_esq[:, 0] += ml
                # (x_pt - x, 0, 0) × fl = (0, -(x_pt - x)*fl[2], +(x_pt - x)*fl[1])
                M_esq[1, 0] += -x_pt * fl[2]
                M_esq[1, 1] += +fl[2]
                M_esq[2, 0] += +x_pt * fl[1]
                M_esq[2, 1] += -fl[1]

        # Cargas distribuídas
        for x1, x2, w_mat in dists_local:
            if x2 <= xa + 1e-9:
                # Toda a carga distribuída está à esquerda do trecho
                for comp in range(3):
                    w1_c, w2_c = w_mat[0, comp], w_mat[1, comp]
                    W_tot = 0.5 * (w1_c + w2_c) * (x2 - x1)
                    if abs(W_tot) < 1e-12:
                        continue
                    x_cg = (
                        x1 + ((x2 - x1) * (w1_c + 2.0 * w2_c)) / (3.0 * (w1_c + w2_c))
                        if abs(w1_c + w2_c) > 1e-12
                        else 0.5 * (x1 + x2)
                    )
                    F_esq[comp, 0] += W_tot
                    # (x_cg - x, 0, 0) × W = (0, -(x_cg - x)*W_z, +(x_cg - x)*W_y)
                    if comp == 1:
                        M_esq[2, 0] += +x_cg * W_tot
                        M_esq[2, 1] += -W_tot
                    elif comp == 2:
                        M_esq[1, 0] += -x_cg * W_tot
                        M_esq[1, 1] += +W_tot
            elif x1 <= x_mid <= x2:
                # Carga distribuída ativa dentro de [xa, xb]
                # P_M(x) = int_{x1}^{x} (x - s) w(s) ds => int_{x1}^{x} (s - x) w(s) ds = -P_M(x)
                for comp in range(3):
                    p_f, p_m = integrate_linear_load_poly(w_mat[0, comp], w_mat[1, comp], x1, x2)
                    F_esq[comp, :] += p_f
                    if comp == 1:
                        M_esq[2, :] += -p_m
                    elif comp == 2:
                        M_esq[1, :] += +p_m

        # Convenção estrita Slide 7 / Prof. Humberto Breves Coda (face +x):
        # N  = -F_esq_x | Qy = -F_esq_y (+y na face +x) | Qz = -F_esq_z (+z na face +x)
        # Mt = -M_esq_x | My = -M_esq_y (+z tracionado, dMy/dx = +Qz)
        # Mz = +M_esq_z (+y tracionado, dMz/dx = +Qy)
        seg = PolynomialSegment(
            x_a=xa,
            x_b=xb,
            N=-F_esq[0].copy(),
            Vy=-F_esq[1].copy(),
            Vz=-F_esq[2].copy(),
            T=-M_esq[0].copy(),
            My=-M_esq[1].copy(),
            Mz=+M_esq[2].copy(),
        )
        segments.append(seg)

    # Verifica equilíbrio no final x = L: R_int(L) == fL e M_int(L) == mL
    last = segments[-1]
    res_L = np.array([
        poly_eval(last.N, L) - fL[0],
        poly_eval(last.Vy, L) - fL[1],
        poly_eval(last.Vz, L) - fL[2],
        poly_eval(last.T, L) - mL[0],
        poly_eval(last.My, L) - mL[1],
        -poly_eval(last.Mz, L) - mL[2],
    ])
    eq_err = float(np.linalg.norm(res_L))

    if is_truss:
        return MemberResults(
            member_id=member_id,
            node_i=mem.i_node.name,
            node_j=mem.j_node.name,
            length=L,
            x_loc=x_loc,
            y_loc=y_loc,
            z_loc=z_loc,
            rotation_deg=rot_deg,
            f_local_ends=f_ends,
            axis_source=axis_source,
            segments=segments,
            deflection_samples={},
            tension_info_Mz="",
            tension_info_My="",
            equilibrium_error=eq_err,
        )

    # Amostra deformadas do PyNite para confirmar fisicamente o lado tracionado
    xs = np.linspace(0.0, L, 41)
    dy_vals = np.array([mem.deflection("dy", float(x), COMBO_NAME) for x in xs], dtype=float)
    dz_vals = np.array([mem.deflection("dz", float(x), COMBO_NAME) for x in xs], dtype=float)

    res = MemberResults(
        member_id=member_id,
        node_i=mem.i_node.name,
        node_j=mem.j_node.name,
        length=L,
        x_loc=x_loc,
        y_loc=y_loc,
        z_loc=z_loc,
        rotation_deg=rot_deg,
        f_local_ends=f_ends,
        axis_source=axis_source,
        segments=segments,
        deflection_samples={"x": xs, "dy": dy_vals, "dz": dz_vals},
        equilibrium_error=eq_err,
    )
    res.tension_info_Mz = describe_tension_side(res, "Mz")
    res.tension_info_My = describe_tension_side(res, "My")
    return res


def eval_member_effort(res: MemberResults, effort: str, x: float) -> float:
    """Avalia o esforço na posição x ∈ [0, L]. Em descontinuidades internas, avalia pelo limite apropriado."""
    effort = EFFORT_KEY_ALIASES.get(effort, effort)
    for idx, seg in enumerate(res.segments):
        if seg.x_a - 1e-9 <= x <= seg.x_b + 1e-9:
            return poly_eval(getattr(seg, effort), x)
        if idx == len(res.segments) - 1:
            return poly_eval(getattr(seg, effort), x)
    return 0.0


def describe_tension_side(res: MemberResults, moment_name: str) -> str:
    """
    Identifica explicitamente qual fibra/face está tracionada (eixos locais e globais)
    e confirma pelo sinal da curvatura da deformada física v''(x) no PyNiteFEA (convenção Slide 7 / Coda):
      - Para Mz (flexão em x-y): sigma_x = +Mz * y / Iz  =>  Mz > 0 traciona +y (deformada v_y'' < 0, côncava p/ -y);
                                                             Mz < 0 traciona -y (deformada v_y'' > 0, côncava p/ +y).
      - Para My (flexão em x-z): sigma_x = +My * z / Iy  =>  My > 0 traciona +z (deformada v_z'' < 0, côncava p/ -z);
                                                             My < 0 traciona -z (deformada v_z'' > 0, côncava p/ +z).
    """
    vals: list[float] = []
    xs = np.linspace(0.0, res.length, 41)
    for seg in res.segments:
        coeffs = getattr(seg, moment_name)
        for x in xs:
            if seg.x_a - 1e-9 <= x <= seg.x_b + 1e-9:
                vals.append(poly_eval(coeffs, float(x)))
    arr = np.array(vals) if vals else np.array([0.0])
    max_v = float(np.max(arr))
    min_v = float(np.min(arr))

    if max(abs(max_v), abs(min_v)) < 1e-7:
        return f"{moment_name} = 0 (sem flexão neste plano)"

    def face_desc(sign: int) -> str:
        if moment_name == "Mz":
            # Mz > 0 -> face +y tracionada; Mz < 0 -> face -y tracionada
            local_face = "+y" if sign > 0 else "-y"
            g_vec = res.y_loc if sign > 0 else -res.y_loc
        else:
            # My > 0 -> face +z tracionada; My < 0 -> face -z tracionada
            local_face = "+z" if sign > 0 else "-z"
            g_vec = res.z_loc if sign > 0 else -res.z_loc
        return f"face {local_face} local (global {global_axis_label(g_vec)})"

    # Validação física pela curvatura numérica da deformada do PyNiteFEA
    dx = res.deflection_samples["x"][1] - res.deflection_samples["x"][0]
    disp = res.deflection_samples["dy"] if moment_name == "Mz" else res.deflection_samples["dz"]
    d2_disp = np.gradient(np.gradient(disp, dx), dx)
    # Ponto de maior |M| no interior para checar d²w/dx²
    mid_idx = int(np.argmax(np.abs(d2_disp[2:-2])) + 2) if len(d2_disp) > 4 else 1
    curv_val = float(d2_disp[mid_idx])

    if min_v >= -1e-7:
        side = face_desc(+1)
        curv_ok = "deformada côncava para -y" if (moment_name == "Mz" and curv_val <= 1e-9) else (
            "deformada côncava para -z" if (moment_name == "My" and curv_val <= 1e-9) else "curvatura verificada"
        )
        return f"Sempre {moment_name} >= 0 -> traciona {side} ({curv_ok})"
    if max_v <= 1e-7:
        side = face_desc(-1)
        curv_ok = "deformada côncava para +y" if (moment_name == "Mz" and curv_val >= -1e-9) else (
            "deformada côncava para +z" if (moment_name == "My" and curv_val >= -1e-9) else "curvatura verificada"
        )
        return f"Sempre {moment_name} <= 0 -> traciona {side} ({curv_ok})"

    return (
        f"Misto (inversão de sinal): onde {moment_name} > 0 traciona {face_desc(+1)}; "
        f"onde {moment_name} < 0 traciona {face_desc(-1)}"
    )


def compute_reactions_and_equilibrium(
    model: FEModel3D,
    data: dict[str, Any],
    node_coords: dict[str, np.ndarray],
) -> tuple[dict[str, dict[str, float]], np.ndarray, np.ndarray]:
    """Extrai reações nodais globais e prova ΣF = 0 e ΣM_O = 0."""
    reactions: dict[str, dict[str, float]] = {}
    sum_F = np.zeros(3, dtype=float)
    sum_M = np.zeros(3, dtype=float)

    for ap in data["apoios"]:
        nid = str(ap["no"])
        node = model.nodes[nid]
        rxn = {
            "FX": clean_val(float(node.RxnFX.get(COMBO_NAME, 0.0))),
            "FY": clean_val(float(node.RxnFY.get(COMBO_NAME, 0.0))),
            "FZ": clean_val(float(node.RxnFZ.get(COMBO_NAME, 0.0))),
            "MX": clean_val(float(node.RxnMX.get(COMBO_NAME, 0.0))),
            "MY": clean_val(float(node.RxnMY.get(COMBO_NAME, 0.0))),
            "MZ": clean_val(float(node.RxnMZ.get(COMBO_NAME, 0.0))),
        }
        reactions[nid] = rxn
        f_vec = np.array([rxn["FX"], rxn["FY"], rxn["FZ"]], dtype=float)
        m_vec = np.array([rxn["MX"], rxn["MY"], rxn["MZ"]], dtype=float)
        r_pos = node_coords[nid]
        sum_F += f_vec
        sum_M += m_vec + np.cross(r_pos, f_vec)

    # Cargas nodais aplicadas
    for no, direction, val in expand_nodal_loads(data["cargas_nodais"]):
        r_pos = node_coords[no]
        f_vec = np.zeros(3)
        m_vec = np.zeros(3)
        idx = {"X": 0, "Y": 1, "Z": 2}[direction[1]]
        if direction[0] == "F":
            f_vec[idx] = val
        else:
            m_vec[idx] = val
        sum_F += f_vec
        sum_M += m_vec + np.cross(r_pos, f_vec)

    # Cargas concentradas em barras
    for pt in data["cargas_concentradas_barra"]:
        bid = str(pt["barra"])
        mem = model.members[bid]
        R = np.array(mem.T(), dtype=float)[0:3, 0:3]
        fl, ml = load_to_local_components(str(pt["direcao"]), float(pt["valor"]), R)
        f_glob = R.T @ fl
        m_glob = R.T @ ml
        x_pt = float(pt["x"])
        r_pos = node_coords[mem.i_node.name] + x_pt * R[0]
        sum_F += f_glob
        sum_M += m_glob + np.cross(r_pos, f_glob)

    # Cargas distribuídas em barras
    for dist in data["cargas_distribuidas_barra"]:
        bid = str(dist["barra"])
        mem = model.members[bid]
        L = float(mem.L())
        R = np.array(mem.T(), dtype=float)[0:3, 0:3]
        x1 = 0.0 if dist.get("x1") is None else float(dist["x1"])
        x2 = L if dist.get("x2") is None else float(dist["x2"])
        w1 = float(dist["w1"])
        w2 = float(dist.get("w2", w1))
        W_tot = 0.5 * (w1 + w2) * (x2 - x1)
        if abs(W_tot) < 1e-12:
            continue
        x_cg = x1 + ((x2 - x1) * (w1 + 2.0 * w2)) / (3.0 * (w1 + w2)) if abs(w1 + w2) > 1e-12 else 0.5 * (x1 + x2)
        fl, _ = load_to_local_components(str(dist["direcao"]), W_tot, R)
        f_glob = R.T @ fl
        r_pos = node_coords[mem.i_node.name] + x_cg * R[0]
        sum_F += f_glob
        sum_M += np.cross(r_pos, f_glob)

    return reactions, sum_F, sum_M


def compute_corner_transfers(
    model: FEModel3D,
    results_map: dict[str, MemberResults],
    data: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Analisa a transferência vetorial de momentos internos nos nós que conectam 2+ barras não-colineares.
    """
    node_incidences: dict[str, list[tuple[str, str]]] = {str(n["id"]): [] for n in data["nos"]}
    for b in data["barras"]:
        bid = str(b["id"])
        node_incidences[str(b["no_i"])].append((bid, "i"))
        node_incidences[str(b["no_j"])].append((bid, "j"))

    transfers: list[dict[str, Any]] = []
    for nid, inc in node_incidences.items():
        if len(inc) < 2:
            continue
        # Verifica se há barras não-colineares no nó
        dirs = [results_map[bid].x_loc for bid, _ in inc]
        non_collinear = any(np.linalg.norm(np.cross(dirs[0], d)) > 1e-4 for d in dirs[1:])
        if not non_collinear:
            continue

        entries = []
        for bid, end in inc:
            res = results_map[bid]
            x_eval = 0.0 if end == "i" else res.length
            T_val = clean_val(eval_member_effort(res, "T", x_eval))
            My_val = clean_val(eval_member_effort(res, "My", x_eval))
            Mz_val = clean_val(eval_member_effort(res, "Mz", x_eval))
            # Vetor momento interno na face +x no referencial global: M_glob = Mt*x_loc + My*y_loc - Mz*z_loc
            M_glob = T_val * res.x_loc + My_val * res.y_loc - Mz_val * res.z_loc
            # Nota de sinal no nó: barra entrando no nó (+x chega) exerce M_int no nó; barra saindo (-x) exerce -M_int
            sign_on_node = +1.0 if end == "j" else -1.0
            entries.append({
                "barra": bid,
                "extremidade": f"{end} (x={x_eval:.3g})",
                "T": T_val,
                "My": My_val,
                "Mz": Mz_val,
                "M_glob_interno": M_glob,
                "M_glob_no_equilibrio": sign_on_node * M_glob,
            })

        transfers.append({"no": nid, "barras": entries})
    return transfers


def print_terminal_report(
    data: dict[str, Any],
    node_coords: dict[str, np.ndarray],
    results_map: dict[str, MemberResults],
    reactions: dict[str, dict[str, float]],
    sum_F: np.ndarray,
    sum_M: np.ndarray,
    transfers: list[dict[str, Any]],
) -> None:
    uF = data["unidades"].get("forca", "kN")
    uL = data["unidades"].get("comprimento", "m")
    uM = f"{uF}·{uL}"

    sep = "=" * 88
    sub = "-" * 88

    if is_truss_2d(data):
        plane = detect_truss_plane(data)
        in_dofs = ("DX", "DY") if plane == "XY" else ("DX", "DZ")
        print(sep)
        print("RELATÓRIO DE ANÁLISE ESTRUTURAL — TRELIÇA 2D (SEM DEFORMAÇÕES)")
        print(f"Exercício : {data['titulo']}  [{data['nome']}]")
        print(f"Tipo      : trelica_2d  |  Plano: {plane}  |  Unidades: {uF}, {uL}")
        print(sep)

        print("\n1. RESUMO DA GEOMETRIA, APOIOS NO PLANO E CARGAS NODAIS")
        print(sub)
        print("Nós:")
        for n in data["nos"]:
            print(f"  - Nó {n['id']:<4s}: (X={n['x']:>8.3f}, Y={n['y']:>8.3f}, Z={n['z']:>8.3f}) {uL}")

        print("\nBarras (sentido i -> j, apenas esforço axial N):")
        for b in data["barras"]:
            res = results_map[str(b["id"])]
            print(f"  - Barra {res.member_id:<4s}: {res.node_i} -> {res.node_j} | L = {res.length:.4g} {uL} | x_loc = {vec_str(res.x_loc, 3)}")

        print("\nApoios no plano:")
        for ap in data["apoios"]:
            dofs = [k for k in in_dofs if ap.get(k, False)]
            desc = f" ({ap['descricao']})" if ap.get("descricao") else ""
            print(f"  - Nó {ap['no']:<4s}: restringe [{', '.join(dofs)}]{desc}")

        print("\nCargas nodais:")
        has_loads = False
        for no, direction, val in expand_nodal_loads(data["cargas_nodais"]):
            has_loads = True
            print(f"  - Nó {no}: {direction} = {val:+.4g} {uF}")
        if not has_loads:
            print("  - (Nenhuma carga nodal informada)")

        print("\n2. REAÇÕES DE APOIO E PROVA DE EQUILÍBRIO GLOBAL")
        print(sub)
        for nid, rxn in reactions.items():
            print(
                f"  - Apoio {nid:<4s}: "
                f"Rx={rxn['FX']:+10.4f} {uF}, Ry={rxn['FY']:+10.4f} {uF}, Rz={rxn['FZ']:+10.4f} {uF}"
            )
        ok_eq = np.linalg.norm(sum_F) < 1e-5 and np.linalg.norm(sum_M) < 1e-5
        status = "[OK - EQUILÍBRIO GLOBAL VERIFICADO]" if ok_eq else "[ATENÇÃO - RESÍDUO DE EQUILÍBRIO]"
        print(
            f"\n  Prova de Equilíbrio {status}\n"
            f"    ΣFx = {clean_val(sum_F[0]):+.6e} {uF},  ΣFy = {clean_val(sum_F[1]):+.6e} {uF},  ΣFz = {clean_val(sum_F[2]):+.6e} {uF}\n"
            f"    ΣMx = {clean_val(sum_M[0]):+.6e} {uM}, ΣMy = {clean_val(sum_M[1]):+.6e} {uM}, ΣMz = {clean_val(sum_M[2]):+.6e} {uM}"
        )

        print("\n3. ESFORÇO NORMAL N NAS BARRAS (TRAÇÃO + / COMPRESSÃO -)")
        print(sub)
        for b in data["barras"]:
            res = results_map[str(b["id"])]
            n_val = clean_val(eval_member_effort(res, "N", 0.0))
            state = classify_axial_force(n_val)
            print(f"  - Barra {res.member_id:<4s} ({res.node_i} -> {res.node_j}, L={res.length:.4g} {uL}): N = {n_val:+10.4f} {uF}  [{state}]")
        print("\n" + sep)
        return

    eixo_vert_txt = f"+{data['eixo_vertical']}" if data.get("eixo_vertical") else "Não fixado (eixos locais por barra)"
    print(sep)
    print(f"RELATÓRIO DE ANÁLISE ESTRUTURAL (PADRÃO EESC-USP / PROF. CODA)")
    print(f"Exercício : {data['titulo']}  [{data['nome']}]")
    print(f"Tipo      : {data['tipo']}  |  Eixo vertical global: {eixo_vert_txt}  |  Unidades: {uF}, {uL}")
    print(sep)

    # 1. Resumo da geometria lida
    print("\n1. RESUMO DA GEOMETRIA, EIXOS LOCAIS, APOIOS E CARGAS")
    print(sub)
    print("Nós:")
    for n in data["nos"]:
        print(f"  - Nó {n['id']:<4s}: (X={n['x']:>8.3f}, Y={n['y']:>8.3f}, Z={n['z']:>8.3f}) {uL}")

    print("\nBarras (sentido i -> j, triedro dextrógiro x × y = z):")
    for b in data["barras"]:
        res = results_map[str(b["id"])]
        rel = normalize_releases(b.get("rotulas"))
        rel_list = [k for k, v in rel.items() if v]
        rel_txt = f" | Rótulas: {', '.join(rel_list)}" if rel_list else ""
        print(
            f"  - Barra {res.member_id:<4s}: {res.node_i} -> {res.node_j} | L = {res.length:.4g} {uL} | "
            f"rot={res.rotation_deg:.2f}°{rel_txt}"
        )
        print(
            f"      x_loc = {vec_str(res.x_loc, 3)} | y_loc = {vec_str(res.y_loc, 3)} | "
            f"z_loc = {vec_str(res.z_loc, 3)} | Origem: {res.axis_source}"
        )

    print("\nApoios:")
    for ap in data["apoios"]:
        dofs = [k for k in ("DX", "DY", "DZ", "RX", "RY", "RZ") if ap.get(k, False)]
        desc = f" ({ap['descricao']})" if ap.get("descricao") else ""
        print(f"  - Nó {ap['no']:<4s}: restringe [{', '.join(dofs)}]{desc}")

    print("\nCarregamentos:")
    has_loads = False
    for no, direction, val in expand_nodal_loads(data["cargas_nodais"]):
        has_loads = True
        unit = uF if direction.startswith("F") else uM
        print(f"  - Carga Nodal em {no}: {direction} = {val:+.4g} {unit}")
    for pt in data["cargas_concentradas_barra"]:
        has_loads = True
        unit = uF if str(pt["direcao"]).upper().startswith("F") else uM
        print(f"  - Carga Concentrada na Barra {pt['barra']}: {pt['direcao']} = {float(pt['valor']):+.4g} {unit} em x = {float(pt['x']):.4g} {uL}")
    for dist in data["cargas_distribuidas_barra"]:
        has_loads = True
        x1 = 0.0 if dist.get("x1") is None else float(dist["x1"])
        L_bar = results_map[str(dist["barra"])].length
        x2 = L_bar if dist.get("x2") is None else float(dist["x2"])
        print(
            f"  - Carga Distribuída na Barra {dist['barra']}: {dist['direcao']} de "
            f"w1 = {float(dist['w1']):+.4g} a w2 = {float(dist.get('w2', dist['w1'])):+.4g} {uF}/{uL} "
            f"em x ∈ [{x1:.4g}, {x2:.4g}] {uL}"
        )
    if not has_loads:
        print("  - (Nenhuma carga informada)")

    # 2. Reações de apoio e prova de equilíbrio
    print("\n2. REAÇÕES DE APOIO GLOBAIS E PROVA DE EQUILÍBRIO")
    print(sub)
    for nid, rxn in reactions.items():
        print(
            f"  - Apoio {nid:<4s}: "
            f"Rx={rxn['FX']:+10.4f} {uF}, Ry={rxn['FY']:+10.4f} {uF}, Rz={rxn['FZ']:+10.4f} {uF} | "
            f"Mx={rxn['MX']:+10.4f} {uM}, My={rxn['MY']:+10.4f} {uM}, Mz={rxn['MZ']:+10.4f} {uM}"
        )

    ok_eq = np.linalg.norm(sum_F) < 1e-5 and np.linalg.norm(sum_M) < 1e-5
    status = "[OK - EQUILÍBRIO GLOBAL VERIFICADO]" if ok_eq else "[ATENÇÃO - RESÍDUO DE EQUILÍBRIO]"
    print(
        f"\n  Prova de Equilíbrio {status}\n"
        f"    ΣFx = {clean_val(sum_F[0]):+.6e} {uF},  ΣFy = {clean_val(sum_F[1]):+.6e} {uF},  ΣFz = {clean_val(sum_F[2]):+.6e} {uF}\n"
        f"    ΣMx = {clean_val(sum_M[0]):+.6e} {uM}, ΣMy = {clean_val(sum_M[1]):+.6e} {uM}, ΣMz = {clean_val(sum_M[2]):+.6e} {uM}"
    )

    # 3. Esforços analíticos por barra
    print("\n3. ESFORÇOS SOLICITANTES POR BARRA (x ∈ [0, L]) E FIBRA TRACIONADA")
    print(sub)
    efforts_order = [("N", uF), ("Vy", uF), ("Vz", uF), ("T", uM), ("My", uM), ("Mz", uM)]

    for b in data["barras"]:
        res = results_map[str(b["id"])]
        print(f"\n  >>> Barra {res.member_id} ({res.node_i} -> {res.node_j}, L = {res.length:.4g} {uL}) | Erro equilíbrio interno em x=L: {res.equilibrium_error:.2e}")
        print(f"      Eixos locais: x={vec_str(res.x_loc, 3)} | y={vec_str(res.y_loc, 3)} | z={vec_str(res.z_loc, 3)}")

        for seg_idx, seg in enumerate(res.segments, start=1):
            print(f"      Trecho {seg_idx}: x ∈ [{seg.x_a:.4g}, {seg.x_b:.4g}] {uL}")
            for eff, unit in efforts_order:
                disp_eff = EFFORT_DISPLAY_LABELS.get(eff, eff)
                coeffs = getattr(seg, eff)
                v0 = clean_val(poly_eval(coeffs, seg.x_a))
                vL = clean_val(poly_eval(coeffs, seg.x_b))
                ext_pts = poly_extrema_in_segment(coeffs, seg.x_a, seg.x_b)
                max_x, max_v = max(ext_pts, key=lambda t: t[1])
                min_x, min_v = min(ext_pts, key=lambda t: t[1])
                expr = poly_format(coeffs)
                extra = ""
                if abs(max_v - max(v0, vL)) > 1e-6 or abs(min_v - min(v0, vL)) > 1e-6:
                    extra = f" | mín={clean_val(min_v):+.4g} (x={min_x:.3g}), máx={clean_val(max_v):+.4g} (x={max_x:.3g})"
                print(
                    f"        {disp_eff:<2s}(x) = {expr:<24s} {unit:<6s} | "
                    f"x={seg.x_a:.3g}: {v0:+.4g} | x={seg.x_b:.3g}: {vL:+.4g}{extra}"
                )

        print(f"      [Fibra Tracionada Mz (acoplado a Qy)]: {res.tension_info_Mz}")
        print(f"      [Fibra Tracionada My (acoplado a Qz)]: {res.tension_info_My}")

    # 4. Transferência vetorial de momentos nos nós de canto
    print("\n4. TRANSFERÊNCIA VETORIAL DE MOMENTOS NOS NÓS DE CANTO")
    print(sub)
    if not transfers:
        print("  (Nenhum nó de canto com barras não-colineares encontrado)")
    else:
        for tr in transfers:
            print(f"\n  Nó de canto {tr['no']}:")
            sum_eq = np.zeros(3)
            for item in tr["barras"]:
                sum_eq += item["M_glob_no_equilibrio"]
                print(
                    f"    - Barra {item['barra']} ({item['extremidade']}): "
                    f"Mt={item['T']:+.4g}, My={item['My']:+.4g}, Mz={item['Mz']:+.4g} {uM} "
                    f"-> M_global_interno = {vec_str(item['M_glob_interno'], 3)} {uM}"
                )
            print(f"    Equilíbrio vetorial de momentos no nó {tr['no']}: ΣM_nó = {vec_str(sum_eq, 6)} {uM}")
    print("\n" + sep)


def _scene_camera_for_data(
    data: dict[str, Any],
    node_coords: dict[str, np.ndarray],
) -> dict[str, Any] | None:
    """Define câmera 3D coerente quando +Y é vertical (para cima ou para baixo, ex.: grelhas no plano XZ)."""
    eixo_v = str(data.get("eixo_vertical") or "").strip().upper()
    if eixo_v == "-Y":
        return dict(up=dict(x=0, y=-1, z=0), eye=dict(x=0.85, y=-1.05, z=-1.65))
    if eixo_v == "Y":
        ys = [float(p[1]) for p in node_coords.values()]
        is_xz_grid = len(ys) > 0 and (max(ys) - min(ys)) < 1e-6
        if is_xz_grid:
            fy_sum = 0.0
            for _no, direction, val in expand_nodal_loads(data.get("cargas_nodais", [])):
                if direction == "FY":
                    fy_sum += float(val)
            for dist in data.get("cargas_distribuidas_barra", []):
                if str(dist.get("direcao")) == "FY":
                    fy_sum += float(dist.get("w1", 0.0)) + float(dist.get("w2", dist.get("w1", 0.0)))
            for pt in data.get("cargas_concentradas_barra", []):
                if str(pt.get("direcao")) == "FY":
                    fy_sum += float(pt.get("valor", 0.0))
            if fy_sum > 1e-6:
                return dict(up=dict(x=0, y=-1, z=0), eye=dict(x=0.85, y=-1.05, z=-1.65))
        return dict(up=dict(x=0, y=1, z=0), eye=dict(x=1.35, y=1.05, z=1.55))
    if eixo_v == "-Z":
        return dict(up=dict(x=0, y=0, z=-1), eye=dict(x=1.35, y=-1.35, z=-1.05))
    return None


def _cube_ranges(points: np.ndarray, pad_frac: float = 0.25) -> dict[str, list[float]]:
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    centers = 0.5 * (mins + maxs)
    span = float(np.max(maxs - mins))
    if span < 1e-6:
        span = 2.0
    half = 0.5 * span * (1.0 + pad_frac)
    return {
        "x": [float(centers[0] - half), float(centers[0] + half)],
        "y": [float(centers[1] - half), float(centers[1] + half)],
        "z": [float(centers[2] - half), float(centers[2] + half)],
    }


def _add_arrow_3d(
    fig: go.Figure,
    start: np.ndarray,
    vec: np.ndarray,
    color: str,
    name: str,
    width: int = 5,
    cone_scale: float = 0.22,
    text_label: str | None = None,
    showlegend: bool = False,
) -> None:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-9:
        return
    end = start + vec
    fig.add_trace(
        go.Scatter3d(
            x=[start[0], end[0]],
            y=[start[1], end[1]],
            z=[start[2], end[2]],
            mode="lines",
            line=dict(color=color, width=width),
            name=name,
            showlegend=showlegend,
            hoverinfo="text",
            text=f"{name}",
        )
    )
    tip = start + 0.92 * vec
    dir_u = vec / norm
    cone_sz = max(norm * cone_scale, 0.08)
    fig.add_trace(
        go.Cone(
            x=[tip[0]],
            y=[tip[1]],
            z=[tip[2]],
            u=[dir_u[0]],
            v=[dir_u[1]],
            w=[dir_u[2]],
            sizemode="absolute",
            sizeref=cone_sz,
            anchor="tail",
            showscale=False,
            colorscale=[[0, color], [1, color]],
            name=name,
            showlegend=False,
            hoverinfo="text",
            text=f"{name}",
        )
    )
    if text_label:
        fig.add_trace(
            go.Scatter3d(
                x=[end[0]],
                y=[end[1]],
                z=[end[2]],
                mode="text",
                text=[text_label],
                textfont=dict(color=color, size=11),
                showlegend=False,
                hoverinfo="skip",
            )
        )


def build_structure_3d_figure(
    model: FEModel3D,
    data: dict[str, Any],
    node_coords: dict[str, np.ndarray],
    results_map: dict[str, MemberResults],
) -> go.Figure:
    """Gera o Modelo 3D interativo completo para validação geométrica antes de ler os diagramas."""
    fig = go.Figure()
    coords_arr = np.array(list(node_coords.values()), dtype=float)
    span = max(float(np.max(coords_arr.max(axis=0) - coords_arr.min(axis=0))), 1.0)
    triad_len = 0.14 * span
    load_len = 0.22 * span

    uF = data["unidades"].get("forca", "kN")
    uL = data["unidades"].get("comprimento", "m")
    uM = f"{uF}·{uL}"

    # 1. Barras e setas de sentido i -> j + tríade local no ponto médio
    for idx, b in enumerate(data["barras"]):
        res = results_map[str(b["id"])]
        pi = node_coords[res.node_i]
        pj = node_coords[res.node_j]
        mid = 0.5 * (pi + pj)

        fig.add_trace(
            go.Scatter3d(
                x=[pi[0], pj[0]],
                y=[pi[1], pj[1]],
                z=[pi[2], pj[2]],
                mode="lines",
                line=dict(color="#1f2937", width=6),
                name="Barras (i → j)" if idx == 0 else f"Barra {res.member_id}",
                showlegend=(idx == 0),
                hovertext=f"Barra {res.member_id}: {res.node_i} → {res.node_j} (L={res.length:.3g} {uL})",
                hoverinfo="text",
            )
        )
        # Seta de sentido i -> j perto de 65% da barra
        arrow_pos = pi + 0.65 * (pj - pi)
        fig.add_trace(
            go.Cone(
                x=[arrow_pos[0]],
                y=[arrow_pos[1]],
                z=[arrow_pos[2]],
                u=[res.x_loc[0]],
                v=[res.x_loc[1]],
                w=[res.x_loc[2]],
                sizemode="absolute",
                sizeref=0.06 * span,
                anchor="center",
                showscale=False,
                colorscale=[[0, "#111827"], [1, "#111827"]],
                showlegend=False,
                hoverinfo="skip",
            )
        )
        # Rótulo da barra
        fig.add_trace(
            go.Scatter3d(
                x=[mid[0]],
                y=[mid[1]],
                z=[mid[2]],
                mode="text",
                text=[f"<b>{res.member_id}</b>"],
                textposition="top center",
                textfont=dict(color="#111827", size=12),
                showlegend=False,
                hoverinfo="skip",
            )
        )

        # Tríade local no ponto médio: x (vermelho), y (verde), z (azul)
        _add_arrow_3d(fig, mid, triad_len * res.x_loc, "#dc2626", "Eixo local x (vermelho)", width=4, cone_scale=0.28, text_label="x", showlegend=(idx == 0))
        _add_arrow_3d(fig, mid, triad_len * res.y_loc, "#16a34a", "Eixo local y (verde)", width=4, cone_scale=0.28, text_label="y", showlegend=(idx == 0))
        _add_arrow_3d(fig, mid, triad_len * res.z_loc, "#2563eb", "Eixo local z (azul)", width=4, cone_scale=0.28, text_label="z", showlegend=(idx == 0))

        # Símbolos de rótulas se houver
        rel = normalize_releases(b.get("rotulas"))
        if any(rel[k] for k in ("Rxi", "Ryi", "Rzi")):
            p_ri = pi + 0.05 * (pj - pi)
            fig.add_trace(go.Scatter3d(x=[p_ri[0]], y=[p_ri[1]], z=[p_ri[2]], mode="markers", marker=dict(size=7, color="white", line=dict(color="#d97706", width=2)), name="Rótula", showlegend=False))
        if any(rel[k] for k in ("Rxj", "Ryj", "Rzj")):
            p_rj = pj - 0.05 * (pj - pi)
            fig.add_trace(go.Scatter3d(x=[p_rj[0]], y=[p_rj[1]], z=[p_rj[2]], mode="markers", marker=dict(size=7, color="white", line=dict(color="#d97706", width=2)), name="Rótula", showlegend=False))

    # 2. Nós e Apoios
    support_map = {str(ap["no"]): ap for ap in data["apoios"]}
    sup_x, sup_y, sup_z, sup_txt = [], [], [], []
    free_x, free_y, free_z, free_txt = [], [], [], []
    for n in data["nos"]:
        nid = str(n["id"])
        p = node_coords[nid]
        if nid in support_map:
            ap = support_map[nid]
            dofs = [k for k in ("DX", "DY", "DZ", "RX", "RY", "RZ") if ap.get(k, False)]
            sup_x.append(p[0]); sup_y.append(p[1]); sup_z.append(p[2])
            sup_txt.append(f"<b>{nid}</b> (Apoio: {', '.join(dofs)})")
        else:
            free_x.append(p[0]); free_y.append(p[1]); free_z.append(p[2])
            free_txt.append(f"<b>{nid}</b>")

    if free_x:
        fig.add_trace(
            go.Scatter3d(
                x=free_x, y=free_y, z=free_z,
                mode="markers+text",
                marker=dict(size=6, color="#374151"),
                text=free_txt,
                textposition="top center",
                name="Nós livres",
            )
        )
    if sup_x:
        fig.add_trace(
            go.Scatter3d(
                x=sup_x, y=sup_y, z=sup_z,
                mode="markers+text",
                marker=dict(size=10, symbol="diamond", color="#7c3aed"),
                text=sup_txt,
                textposition="bottom center",
                name="Apoios",
            )
        )

    # 3. Cargas nodais e cargas nas barras
    all_pts_for_bounds = [coords_arr]
    first_load = True

    def add_load_vector(pos: np.ndarray, vec_glob: np.ndarray, label: str, is_moment: bool) -> None:
        nonlocal first_load
        mag = float(np.linalg.norm(vec_glob))
        if mag < EPS:
            return
        dir_u = vec_glob / mag
        color = "#db2777" if is_moment else "#ea580c"
        # Desenha seta apontando para o ponto de aplicação (ou saindo no sentido do vetor)
        vec_draw = load_len * dir_u
        start = pos - vec_draw if not is_moment else pos
        _add_arrow_3d(
            fig, start, vec_draw, color,
            name="Cargas" if first_load else label,
            width=6, cone_scale=0.25, text_label=label, showlegend=first_load,
        )
        first_load = False
        all_pts_for_bounds.append(np.array([start, start + vec_draw]))

    for no, direction, val in expand_nodal_loads(data["cargas_nodais"]):
        v = np.zeros(3)
        v[{"X": 0, "Y": 1, "Z": 2}[direction[1]]] = val
        unit = uF if direction.startswith("F") else uM
        add_load_vector(node_coords[no], v, f"{direction}={val:+.3g} {unit}", is_moment=direction.startswith("M"))

    for pt in data["cargas_concentradas_barra"]:
        bid = str(pt["barra"])
        res = results_map[bid]
        R = np.vstack([res.x_loc, res.y_loc, res.z_loc])
        fl, ml = load_to_local_components(str(pt["direcao"]), float(pt["valor"]), R)
        pos = node_coords[res.node_i] + float(pt["x"]) * res.x_loc
        if np.linalg.norm(fl) > EPS:
            add_load_vector(pos, R.T @ fl, f"{pt['direcao']}={float(pt['valor']):+.3g} {uF}", is_moment=False)
        if np.linalg.norm(ml) > EPS:
            add_load_vector(pos, R.T @ ml, f"{pt['direcao']}={float(pt['valor']):+.3g} {uM}", is_moment=True)

    for dist in data["cargas_distribuidas_barra"]:
        bid = str(dist["barra"])
        res = results_map[bid]
        R = np.vstack([res.x_loc, res.y_loc, res.z_loc])
        x1 = 0.0 if dist.get("x1") is None else float(dist["x1"])
        x2 = res.length if dist.get("x2") is None else float(dist["x2"])
        w1 = float(dist["w1"])
        w2 = float(dist.get("w2", w1))
        w_max = max(abs(w1), abs(w2), EPS)
        for s_frac in np.linspace(0.0, 1.0, 5):
            xs = x1 + s_frac * (x2 - x1)
            ws = w1 + s_frac * (w2 - w1)
            if abs(ws) < EPS:
                continue
            fl, _ = load_to_local_components(str(dist["direcao"]), ws, R)
            f_glob = R.T @ fl
            dir_u = unit_vec(f_glob)
            pos = node_coords[res.node_i] + xs * res.x_loc
            vec_draw = (0.75 * load_len * abs(ws) / w_max) * dir_u
            start = pos - vec_draw
            lbl = f"{dist['direcao']}={ws:+.3g} {uF}/{uL}" if abs(s_frac - 0.5) < 0.01 else ""
            _add_arrow_3d(fig, start, vec_draw, "#ea580c", name="Carga distribuída", width=4, cone_scale=0.25, text_label=lbl, showlegend=False)
            all_pts_for_bounds.append(np.array([start, pos]))

    bounds = _cube_ranges(np.vstack(all_pts_for_bounds))
    scene_cfg: dict[str, Any] = dict(
        xaxis=dict(title=f"X ({uL})", range=bounds["x"]),
        yaxis=dict(title=f"Y ({uL})", range=bounds["y"]),
        zaxis=dict(title=f"Z ({uL})", range=bounds["z"]),
        aspectmode="cube",
    )
    cam = _scene_camera_for_data(data, node_coords)
    if cam is not None:
        scene_cfg["camera"] = cam
    fig.update_layout(
        title=f"Modelo 3D de Validação — {data['titulo']}<br><sup>Tríade no meio de cada barra: x (vermelho), y (verde), z (azul)</sup>",
        scene=scene_cfg,
        height=640,
        margin=dict(l=10, r=10, t=65, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    )
    return fig


def build_diagram_figure(
    title: str,
    effort: str,
    unit: str,
    data: dict[str, Any],
    node_coords: dict[str, np.ndarray],
    results_map: dict[str, MemberResults],
    tension_side_plot: bool = False,
) -> go.Figure:
    """
    Constrói um diagrama 3D interativo para o esforço especificado (convenção Slide 7 / Coda).
    Quando `tension_side_plot=True` (para fletores Mz e My):
      - Mz > 0 -> plota do lado +y_loc (fibra tracionada); Mz < 0 -> -y_loc.
      - My > 0 -> plota do lado +z_loc (fibra tracionada); My < 0 -> -z_loc.
    """
    effort_key = EFFORT_KEY_ALIASES.get(effort, effort)
    disp_lbl = EFFORT_DISPLAY_LABELS.get(effort_key, effort_key)
    fig = go.Figure()
    coords_arr = np.array(list(node_coords.values()), dtype=float)
    span = max(float(np.max(coords_arr.max(axis=0) - coords_arr.min(axis=0))), 1.0)

    # Encontra máximo global do esforço para normalizar escala visual
    max_abs = 0.0
    for res in results_map.values():
        for seg in res.segments:
            coeffs = getattr(seg, effort_key)
            for x in np.linspace(seg.x_a, seg.x_b, 25):
                max_abs = max(max_abs, abs(poly_eval(coeffs, float(x))))
    scale = (0.26 * span / max_abs) if max_abs > 1e-9 else 0.0

    all_pts = [coords_arr]

    # Eixo da estrutura em cinza escuro
    for idx, b in enumerate(data["barras"]):
        res = results_map[str(b["id"])]
        pi = node_coords[res.node_i]
        pj = node_coords[res.node_j]
        fig.add_trace(
            go.Scatter3d(
                x=[pi[0], pj[0]], y=[pi[1], pj[1]], z=[pi[2], pj[2]],
                mode="lines", line=dict(color="#374151", width=5),
                name="Estrutura" if idx == 0 else res.member_id,
                showlegend=(idx == 0),
                hoverinfo="skip",
            )
        )

        # Direção perpendicular de plotagem no espaço 3D
        if effort_key == "Mz":
            # Mz > 0 traciona +y_loc; Mz < 0 traciona -y_loc => deslocamento = (+Mz) * y_loc
            plot_dir = res.y_loc if tension_side_plot else -res.y_loc
        elif effort_key == "My":
            # My > 0 traciona +z_loc; My < 0 traciona -z_loc => deslocamento = (+My) * z_loc
            plot_dir = res.z_loc
        elif effort_key == "Vy":
            plot_dir = res.y_loc
        elif effort_key == "Vz":
            plot_dir = res.z_loc
        else:
            # N e Mt: usa o eixo local y_loc da barra
            plot_dir = res.y_loc

        for seg_idx, seg in enumerate(res.segments):
            coeffs = getattr(seg, effort_key)
            xs = np.linspace(seg.x_a, seg.x_b, 25)
            vals = np.array([poly_eval(coeffs, float(x)) for x in xs], dtype=float)
            base_pts = np.array([pi + x * res.x_loc for x in xs], dtype=float)
            diag_pts = base_pts + np.outer(vals * scale, plot_dir)
            all_pts.append(diag_pts)

            # Contorno do diagrama
            if np.max(np.abs(vals)) < 1e-7:
                color_line = "#9ca3af"
            elif tension_side_plot:
                color_line = "#b91c1c"
            else:
                color_line = "#0284c7"

            hover = [
                f"Barra {res.member_id} | x={x:.3g} | {disp_lbl}={clean_val(v):+.4g} {unit}"
                for x, v in zip(xs, vals)
            ]
            fig.add_trace(
                go.Scatter3d(
                    x=diag_pts[:, 0], y=diag_pts[:, 1], z=diag_pts[:, 2],
                    mode="lines",
                    line=dict(color=color_line, width=5),
                    name=f"{disp_lbl}" if (idx == 0 and seg_idx == 0) else f"{res.member_id}",
                    showlegend=(idx == 0 and seg_idx == 0),
                    hovertext=hover,
                    hoverinfo="text",
                )
            )

            # Hachuras / linhas de ordenada ligando eixo da barra ao diagrama
            hx, hy, hz = [], [], []
            for p_b, p_d in zip(base_pts[::4], diag_pts[::4]):
                hx.extend([p_b[0], p_d[0], None])
                hy.extend([p_b[1], p_d[1], None])
                hz.extend([p_b[2], p_d[2], None])
            # Sempre fecha extremidades do subtrecho
            for k_end in (0, -1):
                hx.extend([base_pts[k_end, 0], diag_pts[k_end, 0], None])
                hy.extend([base_pts[k_end, 1], diag_pts[k_end, 1], None])
                hz.extend([base_pts[k_end, 2], diag_pts[k_end, 2], None])

            fig.add_trace(
                go.Scatter3d(
                    x=hx, y=hy, z=hz,
                    mode="lines",
                    line=dict(color=color_line, width=2),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )

            # Rótulos numéricos nos extremos e no máximo do subtrecho
            ext_pts = poly_extrema_in_segment(coeffs, seg.x_a, seg.x_b)
            # Evita rótulos duplicados muito próximos
            labeled_x: list[float] = []
            for x_lbl, v_lbl in ext_pts:
                if abs(v_lbl) < 1e-6:
                    continue
                if any(abs(x_lbl - lx) < 0.08 * res.length for lx in labeled_x):
                    continue
                labeled_x.append(x_lbl)
                p_lbl = pi + x_lbl * res.x_loc + (v_lbl * scale) * plot_dir
                txt = f"{v_lbl:+.4g}"
                fig.add_trace(
                    go.Scatter3d(
                        x=[p_lbl[0]], y=[p_lbl[1]], z=[p_lbl[2]],
                        mode="text",
                        text=[f"<b>{txt}</b>"],
                        textfont=dict(color=color_line, size=11),
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )

    bounds = _cube_ranges(np.vstack(all_pts))
    uL = data["unidades"].get("comprimento", "m")
    scene_cfg: dict[str, Any] = dict(
        xaxis=dict(title=f"X ({uL})", range=bounds["x"]),
        yaxis=dict(title=f"Y ({uL})", range=bounds["y"]),
        zaxis=dict(title=f"Z ({uL})", range=bounds["z"]),
        aspectmode="cube",
    )
    cam = _scene_camera_for_data(data, node_coords)
    if cam is not None:
        scene_cfg["camera"] = cam
    fig.update_layout(
        title=title,
        scene=scene_cfg,
        height=540,
        margin=dict(l=10, r=10, t=55, b=10),
    )
    return fig


def _truss_2d_xy(p: np.ndarray, plane: str) -> tuple[float, float]:
    """Projeta ponto 3D para coordenadas (u, v) no plano 2D ('XY' ou 'XZ')."""
    return (float(p[0]), float(p[1])) if plane == "XY" else (float(p[0]), float(p[2]))


def _truss_2d_ranges(pts_2d: np.ndarray, pad_frac: float = 0.25) -> tuple[list[float], list[float]]:
    mins = pts_2d.min(axis=0)
    maxs = pts_2d.max(axis=0)
    centers = 0.5 * (mins + maxs)
    span = max(float(np.max(maxs - mins)), 1.0)
    half = 0.5 * span * (1.0 + pad_frac)
    return [float(centers[0] - half), float(centers[0] + half)], [float(centers[1] - half), float(centers[1] + half)]


def build_truss_model_figure(
    data: dict[str, Any],
    node_coords: dict[str, np.ndarray],
    results_map: dict[str, MemberResults],
) -> go.Figure:
    """Gera o diagrama geométrico 2D da treliça (nós, barras i -> j, apoios e cargas nodais, sem deformações)."""
    plane = detect_truss_plane(data)
    v_name = "Y" if plane == "XY" else "Z"
    in_dofs = ("DX", "DY") if plane == "XY" else ("DX", "DZ")
    uF = data["unidades"].get("forca", "kN")
    uL = data["unidades"].get("comprimento", "m")

    fig = go.Figure()
    pts_2d = np.array([_truss_2d_xy(p, plane) for p in node_coords.values()], dtype=float)
    span = max(float(np.max(pts_2d.max(axis=0) - pts_2d.min(axis=0))), 1.0)
    load_len = 0.18 * span
    all_pts = [pts_2d]

    for idx, b in enumerate(data["barras"]):
        res = results_map[str(b["id"])]
        u_i, v_i = _truss_2d_xy(node_coords[res.node_i], plane)
        u_j, v_j = _truss_2d_xy(node_coords[res.node_j], plane)
        du, dv = u_j - u_i, v_j - v_i
        u_m, v_m = 0.5 * (u_i + u_j), 0.5 * (v_i + v_j)

        fig.add_trace(
            go.Scatter(
                x=[u_i, u_j],
                y=[v_i, v_j],
                mode="lines",
                line=dict(color="#1f2937", width=4),
                name="Barras (i → j)" if idx == 0 else f"Barra {res.member_id}",
                showlegend=(idx == 0),
                hovertext=f"Barra {res.member_id}: {res.node_i} → {res.node_j} (L = {res.length:.4g} {uL})",
                hoverinfo="text",
            )
        )
        # Seta discreta indicando sentido i -> j
        fig.add_annotation(
            x=u_i + 0.62 * du,
            y=v_i + 0.62 * dv,
            ax=u_i + 0.52 * du,
            ay=v_i + 0.52 * dv,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=2,
            arrowsize=1.1,
            arrowwidth=2,
            arrowcolor="#111827",
        )
        fig.add_annotation(
            x=u_m,
            y=v_m,
            text=f"<b>{res.member_id}</b>",
            showarrow=False,
            font=dict(color="#111827", size=12),
            bgcolor="rgba(255,255,255,0.75)",
        )

    # Nós livres e apoios
    sup_map = {str(ap["no"]): ap for ap in data["apoios"]}
    free_u, free_v, free_txt = [], [], []
    sup_u, sup_v, sup_txt = [], [], []
    for n in data["nos"]:
        nid = str(n["id"])
        u, v = _truss_2d_xy(node_coords[nid], plane)
        if nid in sup_map:
            ap = sup_map[nid]
            dofs = [d for d in in_dofs if ap.get(d, False)]
            sup_u.append(u)
            sup_v.append(v)
            sup_txt.append(f"<b>{nid}</b> ({', '.join(dofs)})")
        else:
            free_u.append(u)
            free_v.append(v)
            free_txt.append(f"<b>{nid}</b>")

    if free_u:
        fig.add_trace(
            go.Scatter(
                x=free_u,
                y=free_v,
                mode="markers+text",
                marker=dict(size=10, color="#ffffff", line=dict(color="#111827", width=2.5)),
                text=free_txt,
                textposition="top center",
                name="Nós articulados",
            )
        )
    if sup_u:
        fig.add_trace(
            go.Scatter(
                x=sup_u,
                y=sup_v,
                mode="markers+text",
                marker=dict(size=13, symbol="triangle-up", color="#7c3aed", line=dict(color="#3b0764", width=1.5)),
                text=sup_txt,
                textposition="bottom center",
                name="Apoios no plano",
            )
        )

    # Cargas nodais no plano
    loads_by_node: dict[str, np.ndarray] = {}
    for no, direction, val in expand_nodal_loads(data.get("cargas_nodais", [])):
        vec = loads_by_node.setdefault(no, np.zeros(2, dtype=float))
        if direction == "FX":
            vec[0] += val
        elif (plane == "XY" and direction == "FY") or (plane == "XZ" and direction == "FZ"):
            vec[1] += val

    first_load = True
    for no, vec in loads_by_node.items():
        mag = float(np.linalg.norm(vec))
        if mag < EPS:
            continue
        u, v = _truss_2d_xy(node_coords[no], plane)
        du, dv = (vec[0] / mag) * load_len, (vec[1] / mag) * load_len
        u_start, v_start = u - du, v - dv
        all_pts.append(np.array([[u_start, v_start], [u, v]], dtype=float))
        parts = []
        if abs(vec[0]) > EPS:
            parts.append(f"FX={vec[0]:+.3g}")
        if abs(vec[1]) > EPS:
            parts.append(f"F{v_name}={vec[1]:+.3g}")
        lbl = f"{', '.join(parts)} {uF}"
        fig.add_trace(
            go.Scatter(
                x=[u_start, u],
                y=[v_start, v],
                mode="lines",
                line=dict(color="#ea580c", width=2.5),
                name="Cargas nodais" if first_load else lbl,
                showlegend=first_load,
                hovertext=f"Nó {no}: {lbl}",
                hoverinfo="text",
            )
        )
        first_load = False
        fig.add_annotation(
            x=u,
            y=v,
            ax=u_start,
            ay=v_start,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=2,
            arrowsize=1.3,
            arrowwidth=2.5,
            arrowcolor="#ea580c",
        )
        fig.add_annotation(
            x=u_start,
            y=v_start,
            text=f"<b>{lbl}</b>",
            showarrow=False,
            yshift=10 if dv <= 0 else -10,
            font=dict(color="#c2410c", size=11),
            bgcolor="rgba(255,255,255,0.8)",
        )

    rx, ry = _truss_2d_ranges(np.vstack(all_pts))
    fig.update_layout(
        title=f"Modelo da Treliça 2D (Plano {plane}) — {data['titulo']}<br><sup>Sentido i → j, apoios no plano e cargas nodais (sem deformações)</sup>",
        xaxis=dict(title=f"X ({uL})", range=rx, zeroline=True, zerolinecolor="#cbd5e1", gridcolor="#e2e8f0"),
        yaxis=dict(title=f"{v_name} ({uL})", range=ry, scaleanchor="x", scaleratio=1, zeroline=True, zerolinecolor="#cbd5e1", gridcolor="#e2e8f0"),
        plot_bgcolor="#ffffff",
        height=520,
        margin=dict(l=20, r=20, t=70, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    return fig


def build_truss_normal_figure(
    data: dict[str, Any],
    node_coords: dict[str, np.ndarray],
    results_map: dict[str, MemberResults],
) -> go.Figure:
    """Gera o diagrama 2D de esforço normal N (Tração + em azul, Compressão - em vermelho), sem deformações."""
    plane = detect_truss_plane(data)
    v_name = "Y" if plane == "XY" else "Z"
    uF = data["unidades"].get("forca", "kN")
    uL = data["unidades"].get("comprimento", "m")

    fig = go.Figure()
    pts_2d = np.array([_truss_2d_xy(p, plane) for p in node_coords.values()], dtype=float)
    span = max(float(np.max(pts_2d.max(axis=0) - pts_2d.min(axis=0))), 1.0)

    n_vals = {
        str(b["id"]): clean_val(eval_member_effort(results_map[str(b["id"])], "N", 0.0))
        for b in data["barras"]
    }
    max_abs = max((abs(v) for v in n_vals.values()), default=0.0)
    scale = (0.11 * span / max_abs) if max_abs > 1e-9 else 0.0
    all_pts = [pts_2d]

    shown_legend = {"T": False, "C": False, "0": False}
    for b in data["barras"]:
        bid = str(b["id"])
        res = results_map[bid]
        n_val = n_vals[bid]
        u_i, v_i = _truss_2d_xy(node_coords[res.node_i], plane)
        u_j, v_j = _truss_2d_xy(node_coords[res.node_j], plane)
        du, dv = u_j - u_i, v_j - v_i
        L_2d = math.hypot(du, dv)
        perp_u, perp_v = (-dv / L_2d, du / L_2d) if L_2d > 1e-12 else (0.0, 1.0)

        if n_val > 1e-6:
            kind, color, fill_col, dash, tag = "T", "#0284c7", "rgba(2, 132, 199, 0.16)", "solid", "Tração (+)"
            lbl = f"<b>+{n_val:.4g} {uF} (T)</b>"
        elif n_val < -1e-6:
            kind, color, fill_col, dash, tag = "C", "#dc2626", "rgba(220, 38, 38, 0.16)", "solid", "Compressão (-)"
            lbl = f"<b>{n_val:.4g} {uF} (C)</b>"
        else:
            kind, color, fill_col, dash, tag = "0", "#9ca3af", None, "dash", "Nulo (0)"
            lbl = f"<b>0 {uF}</b>"

        # Faixa constante retangular perpendicular ao eixo indeformado da barra
        if abs(n_val) > 1e-6 and scale > 0.0:
            off = n_val * scale
            poly_u = [u_i, u_j, u_j + off * perp_u, u_i + off * perp_u, u_i]
            poly_v = [v_i, v_j, v_j + off * perp_v, v_i + off * perp_v, v_i]
            all_pts.append(np.column_stack([poly_u[:4], poly_v[:4]]))
            fig.add_trace(
                go.Scatter(
                    x=poly_u,
                    y=poly_v,
                    mode="lines",
                    line=dict(color=color, width=1.5),
                    fill="toself",
                    fillcolor=fill_col,
                    showlegend=False,
                    hoverinfo="skip",
                )
            )

        hover = f"Barra {bid} ({res.node_i} → {res.node_j}) | L={res.length:.4g} {uL} | N = {n_val:+.4g} {uF} | {classify_axial_force(n_val)}"
        fig.add_trace(
            go.Scatter(
                x=[u_i, u_j],
                y=[v_i, v_j],
                mode="lines",
                line=dict(color=color, width=5, dash=dash),
                name=tag if not shown_legend[kind] else bid,
                showlegend=not shown_legend[kind],
                hovertext=hover,
                hoverinfo="text",
            )
        )
        shown_legend[kind] = True

        u_m, v_m = 0.5 * (u_i + u_j), 0.5 * (v_i + v_j)
        fig.add_annotation(
            x=u_m,
            y=v_m,
            text=lbl,
            showarrow=False,
            font=dict(color=color, size=12),
            bgcolor="rgba(255,255,255,0.88)",
            bordercolor=color,
            borderwidth=1,
            borderpad=2,
        )

    # Nós articulados sobrepostos
    node_u = [pt[0] for pt in pts_2d]
    node_v = [pt[1] for pt in pts_2d]
    node_ids = [str(nid) for nid in node_coords.keys()]
    fig.add_trace(
        go.Scatter(
            x=node_u,
            y=node_v,
            mode="markers+text",
            marker=dict(size=9, color="#ffffff", line=dict(color="#111827", width=2)),
            text=[f"<b>{nid}</b>" for nid in node_ids],
            textposition="top center",
            showlegend=False,
            hoverinfo="skip",
        )
    )

    rx, ry = _truss_2d_ranges(np.vstack(all_pts))
    fig.update_layout(
        title=f"Esforço Normal N ({uF}) — Tração (+) vs. Compressão (-)<br><sup>Azul: TRAÇÃO (+) | Vermelho: COMPRESSÃO (-) | Tracejado: Nulo (0)</sup>",
        xaxis=dict(title=f"X ({uL})", range=rx, zeroline=True, zerolinecolor="#cbd5e1", gridcolor="#e2e8f0"),
        yaxis=dict(title=f"{v_name} ({uL})", range=ry, scaleanchor="x", scaleratio=1, zeroline=True, zerolinecolor="#cbd5e1", gridcolor="#e2e8f0"),
        plot_bgcolor="#ffffff",
        height=540,
        margin=dict(l=20, r=20, t=70, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    return fig


def is_pure_out_of_plane_grid(data: dict[str, Any], results_map: dict[str, MemberResults]) -> bool:
    """Verifica se é grelha com carregamento exclusivamente perpendicular ao plano (N ≈ 0, Vz ≈ 0, My ≈ 0)."""
    if str(data.get("tipo", "")).lower() != "grelha":
        return False
    for res in results_map.values():
        for seg in res.segments:
            for eff in ("N", "Vz", "My"):
                coeffs = getattr(seg, eff)
                if np.max(np.abs(coeffs)) > 1e-6:
                    return False
    return True


def generate_html_report(
    output_path: Path,
    model: FEModel3D,
    data: dict[str, Any],
    node_coords: dict[str, np.ndarray],
    results_map: dict[str, MemberResults],
    reactions: dict[str, dict[str, float]],
    sum_F: np.ndarray,
    sum_M: np.ndarray,
    transfers: list[dict[str, Any]],
) -> None:
    uF = data["unidades"].get("forca", "kN")
    uL = data["unidades"].get("comprimento", "m")
    uM = f"{uF}·{uL}"

    if is_truss_2d(data):
        plane = detect_truss_plane(data)
        fig_model = build_truss_model_figure(data, node_coords, results_map)
        fig_normal = build_truss_normal_figure(data, node_coords, results_map)
        div_model = fig_model.to_html(full_html=False, include_plotlyjs=True)
        div_normal = fig_normal.to_html(full_html=False, include_plotlyjs=False)

        rxn_rows = "".join(
            f"<tr><td><b>{html.escape(nid)}</b></td>"
            f"<td>{r['FX']:+.4f}</td><td>{r['FY']:+.4f}</td><td>{r['FZ']:+.4f}</td></tr>"
            for nid, r in reactions.items()
        )
        bar_rows = []
        for b in data["barras"]:
            res = results_map[str(b["id"])]
            n_val = clean_val(eval_member_effort(res, "N", 0.0))
            state = classify_axial_force(n_val)
            bar_rows.append(
                f"<tr><td><b>{html.escape(res.member_id)}</b></td>"
                f"<td>{html.escape(res.node_i)} → {html.escape(res.node_j)}</td>"
                f"<td>{res.length:.4g}</td>"
                f"<td><b>{n_val:+.4f}</b></td>"
                f"<td>{html.escape(state)}</td></tr>"
            )
        page_html = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8" />
<title>Gabarito Treliça 2D — {html.escape(data['titulo'])}</title>
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 24px auto; max-width: 1200px; padding: 0 18px; color: #1f2937; background: #f8fafc; }}
  h1, h2 {{ color: #0f172a; }}
  .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px 20px; margin-bottom: 22px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }}
  .badge {{ display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; background: #dcfce7; color: #166534; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 13px; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 8px 10px; text-align: left; }}
  th {{ background: #f1f5f9; }}
</style>
</head>
<body>
  <div class="card">
    <h1>{html.escape(data['titulo'])}</h1>
    <p><b>Tipo:</b> trelica_2d &nbsp;|&nbsp; <b>Plano:</b> {html.escape(plane)} &nbsp;|&nbsp; <b>Unidades:</b> {html.escape(uF)}, {html.escape(uL)}</p>
    <span class="badge">Equilíbrio global: ΣF = ({clean_val(sum_F[0]):.2e}, {clean_val(sum_F[1]):.2e}, {clean_val(sum_F[2]):.2e}) | ΣM = ({clean_val(sum_M[0]):.2e}, {clean_val(sum_M[1]):.2e}, {clean_val(sum_M[2]):.2e})</span>
  </div>
  <div class="card">
    <h2>1. Geometria, Apoios e Cargas Nodais</h2>
    {div_model}
  </div>
  <div class="card">
    <h2>2. Reações de Apoio</h2>
    <table>
      <thead><tr><th>Nó</th><th>Rx ({uF})</th><th>Ry ({uF})</th><th>Rz ({uF})</th></tr></thead>
      <tbody>{rxn_rows}</tbody>
    </table>
  </div>
  <div class="card">
    <h2>3. Esforço Normal N por Barra (Tração + / Compressão -)</h2>
    {div_normal}
    <table>
      <thead><tr><th>Barra</th><th>Sentido (i → j)</th><th>L ({uL})</th><th>N ({uF})</th><th>Estado</th></tr></thead>
      <tbody>{''.join(bar_rows)}</tbody>
    </table>
  </div>
</body>
</html>
"""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(page_html, encoding="utf-8")
        return

    fig_model = build_structure_3d_figure(model, data, node_coords, results_map)
    pure_grid = is_pure_out_of_plane_grid(data, results_map)

    diagrams: list[go.Figure] = []
    if pure_grid:
        diagrams.append(
            build_diagram_figure(
                f"Cortante Qy ({uF}) — Grelha (com sinal +/-)",
                "Vy", uF, data, node_coords, results_map, tension_side_plot=False,
            )
        )
        diagrams.append(
            build_diagram_figure(
                f"Momento Fletor Mz ({uM}) — Traçado do Lado da Fibra Tracionada",
                "Mz", uM, data, node_coords, results_map, tension_side_plot=True,
            )
        )
        diagrams.append(
            build_diagram_figure(
                f"Momento Torçor Mt ({uM}) — Regra da Mão Direita (com sinal +/-)",
                "T", uM, data, node_coords, results_map, tension_side_plot=False,
            )
        )
    else:
        diagrams.append(build_diagram_figure(f"Esforço Normal N ({uF})", "N", uF, data, node_coords, results_map, False))
        diagrams.append(build_diagram_figure(f"Cortante Qy ({uF})", "Vy", uF, data, node_coords, results_map, False))
        diagrams.append(build_diagram_figure(f"Cortante Qz ({uF})", "Vz", uF, data, node_coords, results_map, False))
        diagrams.append(build_diagram_figure(f"Momento Torçor Mt ({uM})", "T", uM, data, node_coords, results_map, False))
        diagrams.append(build_diagram_figure(f"Momento Fletor My ({uM}) — Lado da Fibra Tracionada", "My", uM, data, node_coords, results_map, True))
        diagrams.append(build_diagram_figure(f"Momento Fletor Mz ({uM}) — Lado da Fibra Tracionada", "Mz", uM, data, node_coords, results_map, True))

    # Monta fragmentos HTML das figuras Plotly
    plot_divs = [fig_model.to_html(full_html=False, include_plotlyjs=True)]
    for fg in diagrams:
        plot_divs.append(fg.to_html(full_html=False, include_plotlyjs=False))

    # Tabelas resumo em HTML
    rxn_rows = "".join(
        f"<tr><td><b>{html.escape(nid)}</b></td>"
        f"<td>{r['FX']:+.4f}</td><td>{r['FY']:+.4f}</td><td>{r['FZ']:+.4f}</td>"
        f"<td>{r['MX']:+.4f}</td><td>{r['MY']:+.4f}</td><td>{r['MZ']:+.4f}</td></tr>"
        for nid, r in reactions.items()
    )

    bar_rows = []
    eff_keys = ["Vy", "Mz", "T"] if pure_grid else ["N", "Vy", "Vz", "T", "My", "Mz"]
    for b in data["barras"]:
        res = results_map[str(b["id"])]
        for seg_idx, seg in enumerate(res.segments, start=1):
            eqs_html = "<br>".join(
                f"<code>{EFFORT_DISPLAY_LABELS.get(ek, ek)}(x) = {html.escape(poly_format(getattr(seg, ek)))}</code> "
                f"(x={seg.x_a:.3g}: {clean_val(poly_eval(getattr(seg, ek), seg.x_a)):+.4g}; "
                f"x={seg.x_b:.3g}: {clean_val(poly_eval(getattr(seg, ek), seg.x_b)):+.4g})"
                for ek in eff_keys
            )
            fib_html = (
                html.escape(res.tension_info_Mz)
                if pure_grid
                else f"<b>Mz:</b> {html.escape(res.tension_info_Mz)}<br><b>My:</b> {html.escape(res.tension_info_My)}"
            )
            bar_rows.append(
                f"<tr><td><b>{html.escape(res.member_id)}</b> ({html.escape(res.node_i)}→{html.escape(res.node_j)})<br>"
                f"<small>Trecho {seg_idx}: [{seg.x_a:.3g}, {seg.x_b:.3g}] {uL}<br>"
                f"x={vec_str(res.x_loc, 2)}, y={vec_str(res.y_loc, 2)}, z={vec_str(res.z_loc, 2)}<br>"
                f"<i>{html.escape(res.axis_source)}</i></small></td>"
                f"<td>{eqs_html}</td><td>{fib_html}</td></tr>"
            )

    transfer_html = ""
    if transfers:
        items = []
        for tr in transfers:
            lines = ", ".join(
                f"Barra {it['barra']} ({it['extremidade']}): Mt={it['T']:+.4g}, My={it['My']:+.4g}, Mz={it['Mz']:+.4g} → M_glob={vec_str(it['M_glob_interno'], 2)}"
                for it in tr["barras"]
            )
            items.append(f"<li><b>Nó {html.escape(tr['no'])}:</b> {html.escape(lines)}</li>")
        transfer_html = f"<h2>Transferência Vetorial de Momentos nos Nós de Canto</h2><ul>{''.join(items)}</ul>"

    eixo_vert_html = html.escape(f"+{data['eixo_vertical']}") if data.get("eixo_vertical") else "Não fixado (eixos locais por barra)"
    page_html = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8" />
<title>Gabarito EESC-USP — {html.escape(data['titulo'])}</title>
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 24px auto; max-width: 1280px; padding: 0 18px; color: #1f2937; background: #f8fafc; }}
  h1, h2 {{ color: #0f172a; }}
  .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px 20px; margin-bottom: 22px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }}
  .badge {{ display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; background: #dcfce7; color: #166534; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 13px; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 8px 10px; text-align: left; vertical-align: top; }}
  th {{ background: #f1f5f9; }}
  code {{ background: #f1f5f9; padding: 1px 4px; border-radius: 4px; }}
</style>
</head>
<body>
  <div class="card">
    <h1>{html.escape(data['titulo'])}</h1>
    <p><b>Tipo:</b> {html.escape(data['tipo'])} &nbsp;|&nbsp; <b>Eixo vertical:</b> {eixo_vert_html} &nbsp;|&nbsp; <b>Unidades:</b> {html.escape(uF)}, {html.escape(uL)}</p>
    <span class="badge">Equilíbrio global: ΣF = ({clean_val(sum_F[0]):.2e}, {clean_val(sum_F[1]):.2e}, {clean_val(sum_F[2]):.2e}) | ΣM = ({clean_val(sum_M[0]):.2e}, {clean_val(sum_M[1]):.2e}, {clean_val(sum_M[2]):.2e})</span>
  </div>

  <div class="card">
    <h2>1. Modelo 3D da Estrutura (Validação Geométrica)</h2>
    <p>Confira nós, sentidos <code>i → j</code>, apoios, cargas e a tríade local no ponto médio de cada barra: <b>x (vermelho)</b>, <b>y (verde)</b>, <b>z (azul)</b>.</p>
    {plot_divs[0]}
  </div>

  <div class="card">
    <h2>2. Reações de Apoio Globais</h2>
    <table>
      <thead><tr><th>Nó</th><th>Rx ({uF})</th><th>Ry ({uF})</th><th>Rz ({uF})</th><th>Mx ({uM})</th><th>My ({uM})</th><th>Mz ({uM})</th></tr></thead>
      <tbody>{rxn_rows}</tbody>
    </table>
    {transfer_html}
  </div>

  <div class="card">
    <h2>3. Equações Analíticas (x ∈ [0, L]) e Fibra Tracionada</h2>
    <table>
      <thead><tr><th>Barra / Trecho</th><th>Equações e Valores nas Extremidades</th><th>Fibra / Face Tracionada</th></tr></thead>
      <tbody>{''.join(bar_rows)}</tbody>
    </table>
  </div>

  <div class="card">
    <h2>4. Diagramas 3D de Esforços Solicitantes</h2>
    {''.join(f'<div style="margin-bottom: 18px;">{d}</div>' for d in plot_divs[1:])}
  </div>
</body>
</html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(page_html, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Solver EESC-USP (Prof. Coda) para Grelhas e Pórticos Espaciais")
    parser.add_argument("json_file", help="Caminho para o arquivo .json da questão (ex: questoes/teste_l.json)")
    parser.add_argument("--no-open", action="store_true", help="Não abrir o HTML automaticamente no navegador")
    args = parser.parse_args()

    json_path = Path(args.json_file).resolve()
    if not json_path.exists():
        print(f"Erro: arquivo não encontrado: {json_path}", file=sys.stderr)
        return 1

    data = parse_input_json(json_path)
    model, node_coords, rotations_used, axis_sources = build_and_solve_model(data)

    truss_2d = is_truss_2d(data)
    results_map: dict[str, MemberResults] = {}
    for b in data["barras"]:
        bid = str(b["id"])
        results_map[bid] = build_member_results(model, bid, rotations_used[bid], axis_sources[bid], is_truss=truss_2d)

    reactions, sum_F, sum_M = compute_reactions_and_equilibrium(model, data, node_coords)
    transfers = compute_corner_transfers(model, results_map, data)

    print_terminal_report(data, node_coords, results_map, reactions, sum_F, sum_M, transfers)

    out_html = Path(__file__).resolve().parent / "gabaritos" / f"{json_path.stem}.html"
    generate_html_report(out_html, model, data, node_coords, results_map, reactions, sum_F, sum_M, transfers)
    print(f"\nRelatório HTML interativo gerado em: {out_html}")

    if not args.no_open:
        try:
            if hasattr(os, "startfile"):
                os.startfile(str(out_html))
            else:
                webbrowser.open(out_html.as_uri())
        except Exception as exc:
            print(f"Aviso: não foi possível abrir o navegador automaticamente ({exc}).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
