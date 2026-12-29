# Pacote Unificado de Submissão — Weizenbaum Conference 2027 (`docs/manuscript/`)

Esta é a **única pasta oficial do artigo** dentro do repositório `ia-uspJailer`. Todas as versões anteriores em Word/Markdown duplicadas e as duas pastas externas temporárias (`D:\Artigos\Weizenbaum2027_Artigo_LaTeX` e `D:\Artigos\Weizenbaum2027_Pesquisa_Cientifica`) foram **consolidadas e removidas**, evitando divergências.

O estilo LaTeX (`sbc-weizenbaum.sty`) segue as regras de formatação de `D:\Artigos\ZEntregues\Rondon\Revisao_TEA\` (`sbc-template.sty`: A4, fonte Times, seções numeradas com ponto, `booktabs`, TikZ, `microtype`, `xurl`, `hyperref` `hidelinks`, referências Chicago 18th Author-Date sem colchetes e com recuo deslocado, e paginação 10 pt no canto inferior direito).

## Execução em um clique

Dê um duplo clique em **`Compilar_Versoes.bat`** e escolha:
- **`[1]` Short Abstract** (`abstract_250w.tex`) → `output/Abstract_250w_BLIND.pdf` + `output/Abstract.txt` (**máx. 250 palavras**)
- **`[2]` Extended Abstract Anonimizado** (`extended_abstract_blind.tex`) → `output/Weizenbaum2027_Extended_Abstract_BLIND.pdf` (**máx. 5.500 caracteres PDF**)
- **`[3]` Artigo Completo Unificado** (`full_article_blind.tex`) → `output/Weizenbaum2027_Full_Article_BLIND.pdf` (8 páginas, TikZ, 9 tabelas, 2 figuras vetoriais + Fig. 1)
- **`[4]` Compilar TODAS as versões** + auditoria (palavras/chars PDF/metadados/anonimato) + `output/Weizenbaum2027_Overleaf_Complete.zip`
- **`[5]` Limpar `.build/`** | **`[6]` Abrir `output/`**

## Inventário de arquivos mantidos nesta pasta

| Arquivo | Função |
| --- | --- |
| `sbc-weizenbaum.sty` | Estilo LaTeX unificado (herda `Revisao_TEA` + regras Weizenbaum 2027) |
| `abstract_250w.tex` | Resumo curto para o portal (≤ 250 palavras) |
| `extended_abstract_blind.tex` | Extended abstract anonimizado para submissão PDF (≤ 5.500 chars) |
| `full_article_blind.tex` | Artigo acadêmico completo unificado e corrigido |
| `references_unified.bib` | Base BibTeX limpa, verificada e anonimizada (sem autocitações/ISBN) |
| `figures/fig1_weizenbaum2027.{png,pdf}` | Comparação pareada e arquivada (sem fotos/dados pessoais) |
| `figures/fig2_stability_curves.{png,pdf}` | Curvas de estabilidade reais (`k=32..128` + perturbações em `k=64`) |
| `Compilar_Versoes.bat` / `compile_versions.py` | Compilador e auditor de um clique (`Tectonic` + `pymupdf` + `pypdf`) |
| `output/` | PDFs finais verificados, `Abstract.txt`, `build_audit.json` e ZIP Overleaf |
| `weizenbaum-2027-notice-evidence.md` | Codificação documental primária (Captura 570/2023+1.054/2025, ENFAST 2026, INTERPOL RPD 2025) |
| `weizenbaum-2027-evidence-ledger.md` | Ledger unificado de evidências, literatura e matriz de decisões |
| `weizenbaum-2027-generated-protocol.md` | Protocolo local do experimento sintético pareado |
| `weizenbaum-2027-review-notes.md` | Registro interno da revisão e checagem de escopo |
| `weizenbaum-2027-venue-notes.md` | Regras verificadas do Weizenbaum 2027 |
| `weizenbaum-2027-submission-spec.md` | Especificação original (documento interno de referência) |
| `eventos-e-publicacao-europa-2027.md` | Notas de eventos europeus e conformidade |

## Principais erros corrigidos na unificação

1. **Contagem de pares de estabilidade:** `60.045` linhas da matriz = `611` diagonais + `29.717` pares distintos não ordenados (não `60.045` comparações distintas).
2. **Revisão manual de duplicatas:** revertida a afirmação falsa presente em `artigo/conteudo.tex` (`threshold_review_sample.csv` está vazio, 0 linhas).
3. **Predições OOF e IC condicional:** atualizado com base em `artifacts/primary_oof_confirmatory/tables/oof_predictions.csv` (replay exato ≤ `3,13×10⁻⁹`; IC 95% condicional `[0,884; 0,908]`).
4. **Reconciliação de AUCs e tautologia Voronoi:** separados explicitamente cosseno primário (`0,896`), fase 2 histórica (`0,929`), diagnóstico in-sample (`0,997`) e margem Voronoi (`1,000` bruto / `0,979` calibrado agrupado / `0,973` não agrupado).
5. **Definição de `duplicate_fraction`:** separados `1,255%` (registros em grupos não-unitários, `119/9.482`) e `0,633%` (excesso líquido `(N - n_groups)/N`, `60/9.482`).
6. **Quebra de linhagem `9.546 → 9.584` (`+38`):** marcada como não resolvida; `source` ausente marcado como não identificável.
7. **Referências e anonimato:** corrigido typo `Dehdastian → Dehdashtian` (Birhane 2024); atualizados `Coston 2026` (FAccT '26, pp. 3105–3128, DOI `10.1145/3805689.3812310`), `Schoeffer et al. 2025` (FAccT '25, DOI `10.1145/3715275.3732070`), `Guerdan et al. 2023` (DOI `10.1145/3593013.3594036`); removidas autocitações, ISBN, DOIs de publicações anteriores, nome de autor, afiliação e metadados.

## Arquivos anteriores descartados (sem backup, conforme solicitado)

- Pastas externas duplicadas: `D:\Artigos\Weizenbaum2027_Artigo_LaTeX\` e `D:\Artigos\Weizenbaum2027_Pesquisa_Cientifica\`
- Em `docs/manuscript/`: os 4 `.docx` antigos em português (`Listas públicas de procurados não medem criminalidade — *.docx`), `Weizenbaum2027_Extended_Abstract_BLIND.{docx,md}`, `Weizenbaum2027_Submission_Audit.json`, `weizenbaum-2027-extended-abstract.{docx,md}`
- Cópia idêntica de reprodução: `artifacts/weizenbaum_2027_generated_audit_repro/` (SHA-256 idêntico a `artifacts/weizenbaum_2027_generated_audit/scientific_results.json`)

> **Nota sobre arquivos fora de `docs/manuscript/`:** `conteudo.tex` (raiz, commitado na tag `paper-v1.1-final`) e `artigo/` (pasta da monografia anterior) permanecem sinalizados no git como versões divergentes anteriores (não alterados automaticamente porque o código de pesquisa e o histórico git ainda os referenciam).
