# Regras Permanentes do Workspace — Pórticos Espaciais e Grelhas (EESC-USP / Prof. Humberto Breves Coda)

---

## 1. REGRA PERMANENTE PARA RESOLUÇÃO DE EXERCÍCIOS POR IMAGEM

Sempre que o usuário enviar uma imagem (ou enunciado) de exercício de **Grelha** ou **Pórtico Espacial** neste workspace:

1. **NUNCA resolver de cabeça.** Todo cálculo estrutural, reação de apoio, equilíbrio, equação de esforço solicitante, identificação de fibra tracionada e diagrama deve sair exclusivamente da execução automática do `solver.py`.
2. **REGRA DE OURO DOS EIXOS GLOBAIS E LOCAIS (PRIORIDADE ESTRITA):**
   - **NUNCA fixar ou presumir o eixo `Z` global como vertical por padrão.** Cada questão do Prof. Coda pode adotar um sistema global diferente (`Y` vertical ou `Z` vertical) e/ou desenhar os eixos locais diretamente nas barras.
   - **Prioridade 1 — Eixos locais explícitos na questão/figura:** ler e respeitar **primeiro** os eixos locais explicitamente indicados no enunciado ou no desenho de cada barra (`x` sempre de `i -> j`; ler `y` e/ou `z` indicados e completar o triedro dextrógiro `x × y = z`, registrando no JSON em `"eixos_locais": {"y": [...], "z": [...]}` — podendo informar apenas `"y"`, apenas `"z"` ou ambos).
   - **Prioridade 2 — Questão sem eixos locais explícitos nas barras:** identificar os eixos globais presentes na figura e, caso haja qualquer ambiguidade, **perguntar ao usuário** ou adotar a origem e a orientação mais claras da figura (informando `"eixo_vertical"` somente quando aplicável àquela questão específica), **deixando a origem e os eixos adotados explícitos no resumo** antes de analisar os diagramas.
3. **Interpretar a imagem e gerar o JSON em `questoes/questao_XX.json`:**
   - Identificar o tipo estrutural (`"grelha"` ou `"portico_espacial"`), origem/coordenadas dos nós, conectividade das barras (`no_i -> no_j`), eixos locais (ou orientação da questão), apoios, rótulas e carregamentos.
   - **Se a estrutura for isostática:** usar propriedades genéricas/unitárias (ex.: `E = 1e6`, `G = 5e5`, `A = 1.0`, `Iy = 1.0`, `Iz = 1.0`, `J = 1.0`).
   - **Se a estrutura for hiperestática:** respeitar rigorosamente as relações exatas de rigidez fornecidas no enunciado (`EI`, `EIy`, `EIz`, `GJ`, `EA`).
4. **Executar o solver no terminal:**
   ```powershell
   .venv\Scripts\python.exe solver.py questoes/questao_XX.json
   ```
5. **Apresentar os resultados completos no chat:**
   - Resumo da geometria lida (nós, origem adotada, barras `i -> j`, eixos locais `x, y, z` e origem de definição, apoios, rótulas e cargas);
   - Reações de apoio globais e prova automática de equilíbrio (`ΣFx, ΣFy, ΣFz = 0` e `ΣMx, ΣMy, ΣMz = 0`);
   - Equações analíticas em `x ∈ [0, L]`, valores nas extremidades (`x = 0` e `x = L`), extremos e **indicação explícita de qual face/fibra está tracionada** em `My` e `Mz`;
   - Transferência vetorial de momentos nos nós de canto;
   - Abrir/informar o relatório interativo `gabaritos/questao_XX.html`.
6. **VALIDAÇÃO OBRIGATÓRIA DO MODELO 3D:**
   - **SEMPRE pedir ao usuário para validar primeiro o Modelo 3D gerado** (posição dos nós, origem, sentidos `i -> j`, apoios, vetores de carga e tríades locais `x, y, z`) no HTML antes de confiar nos diagramas de esforços.

---

## 2. CONVENÇÃO EESC-USP / PROF. HUMBERTO BREVES CODA ADOTADA NO `solver.py`

- **Eixo local `x`:** sempre acompanha o eixo longitudinal da barra, orientado do nó inicial (`i`) para o nó final (`j`).
- **Triedro dextrógiro `(x, y, z)`:** eixos locais ortogonais obedecendo rigorosamente à **regra da mão direita**:
  $$\hat{x} \times \hat{y} = \hat{z}$$
  Os vetores unitários `(x_loc, y_loc, z_loc)` são extraídos diretamente da matriz de rotação `T[0:3, 0:3]` de cada barra no `PyNiteFEA`, respeitando primeiro `"eixos_locais"` da barra e usando `"eixo_vertical"` apenas se explicitamente definido na questão.
- **Acoplamento dos esforços solicitantes (convenção estrita Slide 7 / face `+x`):**
  - `N`: Esforço Normal ao longo de `x` local (`+` tração na face `+x`, `-` compressão).
  - `Mt` (`T`): Momento Torçor em torno de `x` local pela regra da mão direita na face positiva `+x`.
  - `Qy` (cortante no sentido `+y` na face `+x`) $\longleftrightarrow$ `Mz` (momento fletor em torno de `z` local), com $\frac{dQ_y}{dx} = -q_y$ e $\frac{dM_z}{dx} = +Q_y$.
  - `Qz` (cortante no sentido `+z` na face `+x`) $\longleftrightarrow$ `My` (momento fletor em torno de `y` local), com $\frac{dQ_z}{dx} = -q_z$ e $\frac{dM_y}{dx} = +Q_z$.
- **Fibra tracionada e traçado dos diagramas de momento fletor:**
  - `Mz > 0` traciona a face `+y` local (fibras inferiores quando `+y` aponta para baixo); `Mz < 0` traciona a face `-y` local.
  - `My > 0` traciona a face `+z` local; `My < 0` traciona a face `-z` local.
  - Os diagramas de `Mz` e `My` são sempre plotados **do lado da fibra tracionada**, validados pelo sentido físico da deformada da barra.

---

## 3. ESTRUTURA DO JSON DE ENTRADA (`questoes/*.json`)

```json
{
  "nome": "nome_da_questao",
  "titulo": "Título descritivo do exercício",
  "tipo": "portico_espacial",
  "eixo_vertical": null,
  "unidades": {"forca": "kN", "comprimento": "m"},
  "materiais": {
    "padrao": {"E": 1000000.0, "G": 500000.0, "nu": 0.25, "rho": 0.0}
  },
  "secoes": {
    "padrao": {"A": 1.0, "Iy": 1.0, "Iz": 1.0, "J": 1.0}
  },
  "nos": [
    {"id": "A", "x": 0.0, "y": 0.0, "z": 0.0}
  ],
  "barras": [
    {
      "id": "AB",
      "no_i": "A",
      "no_j": "B",
      "material": "padrao",
      "secao": "padrao",
      "eixos_locais": {"y": [0, 1, 0], "z": [0, 0, 1]},
      "rotacao_x_graus": null,
      "rotulas": {}
    }
  ],
  "apoios": [
    {"no": "A", "DX": true, "DY": true, "DZ": true, "RX": false, "RY": false, "RZ": false, "descricao": "Apoio fixo espacial"}
  ],
  "cargas_nodais": [
    {"no": "C", "FX": 0.0, "FY": 0.0, "FZ": -10.0, "MX": 0.0, "MY": 0.0, "MZ": 0.0}
  ],
  "cargas_concentradas_barra": [
    {"barra": "AB", "direcao": "FZ", "valor": -10.0, "x": 2.0}
  ],
  "cargas_distribuidas_barra": [
    {"barra": "AB", "direcao": "FZ", "w1": -5.0, "w2": -5.0, "x1": 0.0, "x2": 4.0}
  ]
}
```
> **Nota:** Em `"barras"`, `"eixos_locais"` pode informar apenas `"y"`, apenas `"z"`, ou ambos (`"y"` e `"z"`), e o `solver.py` completa/valida o triedro dextrógiro `x × y = z`. `"eixo_vertical"` é opcional (`null` por padrão) e só deve ser preenchido quando a questão definir um eixo vertical global e não especificar os eixos locais barra a barra.
