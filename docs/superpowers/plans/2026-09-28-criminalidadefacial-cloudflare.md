# Criminalidade Facial Cloudflare Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Publicar uma página móvel Goosley que compare uma foto com a galeria de embeddings por uma API Cloudflare Container e apresente candidatos e índices empiricamente calibrados.

**Architecture:** O projeto de embeddings produz uma release WebP/manifest e executa a inferência em um serviço Python containerizado. Um Worker Cloudflare aplica os controles de borda e serve referências R2 privadas. O site Goosley contém a página pública cliente e usa a origem da API como configuração de ambiente.

**Tech Stack:** Python 3.11, NumPy, Pandas, OpenCV, Pillow, InsightFace/ONNX Runtime, `http.server`, Cloudflare Workers/Containers/R2/Turnstile, TypeScript, Next.js 16, React 19, Tailwind v4.

**Spec:** `docs/superpowers/specs/2026-09-28-criminalidadefacial-cloudflare-design.md`

## Global Constraints

- Trabalhar somente nas branches atuais; não trocar de branch e não criar commits automaticamente.
- Usar `.venv311` para testes Python; `.venv` atual usa Python 3.14 com NumPy incompatível.
- A interface pública é pt-BR e a rota é `/criminalidadefacial`.
- Nenhum endpoint, log ou manifesto público pode devolver embedding, caminho local, imagem de consulta ou detalhe interno de exceção.
- O percentual é percentil empírico da release; não é probabilidade de identidade ou atributo criminal.
- A release usa somente `artifacts/aligned/` com `embedding_index >= 0`, WebP de lado máximo 384 px e dados binários fora do Git.
- Não criar bucket, segredo, domínio, regra WAF, Turnstile ou deploy na Cloudflare.
- Rodar `graphify update .` no repositório que contém Graphify depois de mudanças substanciais.

## Review Focus

- Consulta com cosseno alto mas sem referência idêntica deve obter percentil/FMR pela distribuição leave-one-out, e não por piso visual fixo — coberto na Tarefa 1.
- Referências quase duplicadas não podem aumentar top-k, CDF de falsos matches ou quantidade de candidatos efetivos — coberto na Tarefa 2.
- Uma linha válida sem recorte alinhado deve interromper a geração, nunca publicar manifesto parcial — coberto na Tarefa 3.
- Imagem malformada, MIME não permitido ou maior que o limite deve ser recusada antes da inferência — coberto na Tarefa 4.
- Falha de câmera, Turnstile, limitação de taxa ou partida fria deve preservar a foto local e mostrar erro acionável, sem resposta técnica crua — coberto na Tarefa 6.

---

### Task 1: Calibração empírica de similaridade

**Files:**
- Create: `face_profile_ml/gallery_calibration.py`
- Create: `tests/test_gallery_calibration.py`
- Modify: `scripts/serve_similarity_app.py`
- Modify: `tests/test_metrics_profile.py`

**Interfaces:**
- Consumes: matriz `float32` de embeddings L2-normalizados, `subject_ids`, `duplicate_group_ids`, e `top_k`.
- Produces: `GalleryCalibration`, com `impostor_max_scores`, `topk_leave_one_out_scores`, `density_leave_one_out_scores`, `percentile(value, distribution) -> float | None` e `false_match_rate(value) -> float | None`.
- Produces: `GallerySimilarityScorer.score_embedding()` com chaves `best_relative_percent`, `aggregate_relative_percent`, `distinctiveness_percent` e `estimated_false_match_rate`.

- [x] **Step 1: Write failing calibration tests**

```python
def test_empirical_percentiles_are_monotonic_and_do_not_use_display_floors():
    calibration = build_gallery_calibration(embeddings, subject_ids, duplicate_groups, top_k=3)
    assert calibration.percentile(0.7, calibration.impostor_max_scores) > calibration.percentile(0.4, calibration.impostor_max_scores)

def test_fmr_is_the_empirical_upper_tail():
    calibration = build_gallery_calibration(embeddings, subject_ids, duplicate_groups, top_k=3)
    assert calibration.false_match_rate(0.8) <= calibration.false_match_rate(0.4)
```

- [x] **Step 2: Run the calibration tests to verify they fail**

Run: `.\.venv311\Scripts\python.exe -m pytest tests\test_gallery_calibration.py -q`  
Expected: FAIL because `face_profile_ml.gallery_calibration` does not exist.

- [x] **Step 3: Implement `build_gallery_calibration(...) -> GalleryCalibration`**

Use only comparisons between different `subject_id` and duplicate group for every leave-one-out reference. Precompute a distribution for maximum impostor cosine, distinct-group weighted top-k, and density. Implement CDF/tail using direct empirical counts; do not use `GalleryScoreWeights`, `_apply_similarity_floors`, or fixed percent anchors.

- [x] **Step 4: Replace the gallery score composition in `GallerySimilarityScorer`**

Keep raw cossines and candidate ordering. Replace `similarity_percent` as the operational result with `aggregate_relative_percent`; retain `similarity_percent` only as a deprecated alias for local response compatibility. Determine `match_strength` from configurable FMR bands, not `threshold_percent=75`. Keep density separate from the aggregate index.

- [x] **Step 5: Extend existing scorer tests and run the focused suite**

Run: `.\.venv311\Scripts\python.exe -m pytest tests\test_gallery_calibration.py tests\test_metrics_profile.py -q`  
Expected: PASS; exact match remains identifiable, but all relative percent assertions derive from calibration rather than fixed display scaling.

- [x] **Step 6: Record task result without committing**

Do not run `git commit`. Record changed files and the focused test result in the execution ledger.

### Task 2: Contrato de galeria deduplicada e resposta sanitizada

**Files:**
- Modify: `scripts/serve_similarity_app.py`
- Modify: `tests/test_metrics_profile.py`

**Interfaces:**
- Consumes: `GalleryCalibration` from Task 1.
- Produces: `score_embedding()` response whose `top_matches` have `match_id`, `subject_id`, `cosine`, `relative_percent` and `image_url`, and never `path`, `resolved_path`, `aligned_path` or embedding.

- [x] **Step 1: Write failing tests for duplicate-safe output and redaction**

```python
def test_duplicate_references_do_not_inflate_aggregate_percent_or_top_matches(...):
    assert score["effective_gallery_count"] == expected_groups
    returned_groups = {scorer.duplicate_group_ids[item["match_id"]] for item in score["top_matches"]}
    assert len(returned_groups) == len(score["top_matches"])

def test_public_match_payload_has_no_local_path_or_embedding(...):
    assert set(match).isdisjoint({"path", "resolved_path", "aligned_path", "embedding"})
```

- [x] **Step 2: Run the tests to verify they fail**

Run: `.\.venv311\Scripts\python.exe -m pytest tests\test_metrics_profile.py -q`  
Expected: FAIL because public payload still includes `path` and duplicate handling is not asserted at the contract boundary.

- [x] **Step 3: Implement public payload projection and unique candidate selection**

Add a private internal match representation for scoring and a public projection for API output. `top_matches` must select the highest member of each duplicate group and include only public fields. Keep the reference route keyed by integer `match_id`.

- [x] **Step 4: Run focused tests**

Run: `.\.venv311\Scripts\python.exe -m pytest tests\test_metrics_profile.py -q`  
Expected: PASS.

- [x] **Step 5: Record task result without committing**

Do not run `git commit`. Record changed files and the focused test result in the execution ledger.

### Task 3: Release WebP e manifesto determinístico

**Files:**
- Create: `scripts/build_criminalidadefacial_release.py`
- Create: `tests/test_criminalidadefacial_release.py`
- Modify: `.gitignore`
- Create: `criminalidadefacial/.gitkeep`

**Interfaces:**
- Consumes: `artifacts/embedding_manifest.csv`, `artifacts/embeddings.npy` e `artifacts/aligned/`.
- Produces: `criminalidadefacial/gallery-release.json` e `criminalidadefacial/references/{match_id:06d}.webp`.
- Produces: `build_release(features_path: Path, aligned_root: Path, output_dir: Path, max_side: int = 384, quality: int = 72) -> ReleaseSummary`.

- [x] **Step 1: Write failing release tests**

```python
def test_build_release_writes_one_webp_and_manifest_record_per_eligible_embedding(tmp_path):
    summary = build_release(features, aligned_root, tmp_path / "criminalidadefacial")
    assert summary.published_count == 2
    assert (tmp_path / "criminalidadefacial/references/000000.webp").is_file()

def test_build_release_fails_when_an_eligible_aligned_crop_is_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="aligned"):
        build_release(features, tmp_path / "missing", tmp_path / "criminalidadefacial")
```

- [x] **Step 2: Run the release tests to verify they fail**

Run: `.\.venv311\Scripts\python.exe -m pytest tests\test_criminalidadefacial_release.py -q`  
Expected: FAIL because the generator does not exist.

- [x] **Step 3: Implement release generation**

Resolve each valid `aligned_path` relative to the repository root, resize with aspect ratio preserved, encode WebP through Pillow, and write the manifest only after every required image has been generated. Include stable `match_id`, `embedding_index`, `subject_id`, `r2_key`, source manifest SHA-256 and embeddings SHA-256. Do not copy raw source paths into the release.

- [x] **Step 4: Ignore generated release binaries while preserving generator metadata**

Add narrow `.gitignore` rules for `criminalidadefacial/references/` and generated release output. Keep `.gitkeep` and scripts trackable; do not change unrelated ignore rules.

- [x] **Step 5: Run release tests and a small smoke release**

Run: `.\.venv311\Scripts\python.exe -m pytest tests\test_criminalidadefacial_release.py -q`  
Expected: PASS.

Run: `.\.venv311\Scripts\python.exe scripts\build_criminalidadefacial_release.py --limit 3 --out-dir tmp\criminalidadefacial-smoke`  
Expected: three valid WebP files and one manifest with no local paths.

- [x] **Step 6: Record task result without committing**

Do not run `git commit`. Record changed files and verification output in the execution ledger.

### Task 4: Serviço Python do Container e contrato HTTP

**Files:**
- Create: `criminalidadefacial/container_api.py`
- Create: `tests/test_criminalidadefacial_container_api.py`
- Create: `criminalidadefacial/Dockerfile`
- Create: `criminalidadefacial/container-requirements.txt`

**Interfaces:**
- Consumes: `GallerySimilarityScorer` from Task 2 and release manifest from Task 3.
- Produces: `create_handler(scorer, max_upload_bytes: int) -> type[BaseHTTPRequestHandler]` serving `GET /health` and `POST /api/score`.
- Produces: a Docker image that listens on port `8080`, packages Python 3.11, ArcFace CPU dependencies and read-only model/release artifacts.

- [x] **Step 1: Write failing HTTP handler tests**

```python
def test_score_handler_rejects_unsupported_mime_and_large_body_before_scorer_runs(...):
    assert response.status == 413
    assert stub_scorer.calls == 0

def test_score_handler_returns_only_public_score_contract(...):
    assert response.status == 200
    assert "embedding" not in response.json
    assert response.json["top_matches"][0]["image_url"].startswith("/api/reference/")
```

- [x] **Step 2: Run handler tests to verify they fail**

Run: `.\.venv311\Scripts\python.exe -m pytest tests\test_criminalidadefacial_container_api.py -q`  
Expected: FAIL because `container_api` does not exist.

- [x] **Step 3: Implement the minimal HTTP API and health endpoint**

Accept only `image/jpeg`, `image/png` and `image/webp`; reject empty or oversized content before decoding. Translate expected errors to the public JSON messages in the spec. Do not implement `/api/reference` in Python: it belongs to the edge Worker/R2 path.

- [x] **Step 4: Implement the container image**

Base on a supported Python 3.11 slim image; install CPU-only dependencies from the explicit requirements file; copy only service code, `face_profile_ml`, the model artifacts and release manifest needed to score. Set unbuffered logs, port 8080, a non-root user, and a command that starts `container_api.py`.

- [x] **Step 5: Run tests and static Docker validation**

Run: `.\.venv311\Scripts\python.exe -m pytest tests\test_criminalidadefacial_container_api.py -q`  
Expected: PASS.

Run: `docker build -f criminalidadefacial\Dockerfile .`  
Expected: successful image build if Docker is available; otherwise record the unavailable local prerequisite without substituting a deploy.

- [x] **Step 6: Record task result without committing**

Do not run `git commit`. Record changed files and verification output in the execution ledger.

### Task 5: Worker Cloudflare para Container e R2

**Files:**
- Create: `criminalidadefacial/worker/src/index.ts`
- Create: `criminalidadefacial/worker/src/container.ts`
- Create: `criminalidadefacial/worker/wrangler.jsonc`
- Create: `criminalidadefacial/worker/package.json`
- Create: `criminalidadefacial/worker/tsconfig.json`
- Create: `criminalidadefacial/worker/test/api-contract.test.ts`

**Interfaces:**
- Consumes: container HTTP API from Task 4 and `gallery-release.json` R2 keys from Task 3.
- Produces: public `POST /api/score`, public `GET /api/reference/:matchId`, and `FaceSimilarityContainer extends Container` bound as `FACE_SIMILARITY_CONTAINER`.

- [x] **Step 1: Write failing Worker contract tests**

```ts
test("rejects an untrusted origin and an invalid Turnstile result before forwarding", async () => {
  const response = await worker.fetch(scoreRequest, env);
  assert.equal(response.status, 403);
  assert.equal(containerCalls, 0);
});

test("serves only a versioned WebP object for a numeric reference id", async () => {
  const response = await worker.fetch(referenceRequest, env);
  assert.equal(response.headers.get("Content-Type"), "image/webp");
});
```

- [x] **Step 2: Run Worker tests to verify they fail**

Run: `npm test -- --test-name-pattern="similaridade"` from `criminalidadefacial/worker`  
Expected: FAIL because worker sources and test wiring do not exist.

- [x] **Step 3: Implement edge validation and Container proxy**

Use a persistent Cloudflare rate-limit binding or configured WAF rule contract, not a process-local map. Verify Turnstile with a Worker secret in production. Answer CORS preflight and set `Access-Control-Allow-Origin` only for the configured Goosley origin. Use `getRandom()` and `startAndWaitForPorts()` before forwarding score requests. Forward only validated method, body and required MIME metadata; remove internal Container headers from the result.

- [x] **Step 4: Implement R2 reference delivery and configuration**

Load `gallery-release.json` from a private R2 binding, map numeric `matchId` to its `r2_key`, and return only the WebP object with immutable versioned caching. Configure the Container Durable Object binding, migration, R2 binding, allowed origin, required secrets by name, `enableInternet = false`, port 8080 and explicit maximum instance count. Do not place values for Cloudflare IDs or secrets in source control.

- [x] **Step 5: Run Worker validation**

Run: `npm test` from `criminalidadefacial/worker`  
Expected: PASS.

Run: `npx wrangler deploy --dry-run --config wrangler.jsonc` from `criminalidadefacial/worker`  
Expected: configuration validates without deploying; record missing credentials/tools rather than bypassing validation.

- [x] **Step 6: Record task result without committing**

Do not run `git commit`. Record changed files and verification output in the execution ledger.

### Task 6: Página móvel pública no Goosley

**Files:**
- Create: `C:\Users\Henrique Lima\Desktop\Goosley\site-goosley\src\app\criminalidadefacial\page.tsx`
- Create: `C:\Users\Henrique Lima\Desktop\Goosley\site-goosley\src\components\CriminalidadeFacialClient.tsx`
- Create: `C:\Users\Henrique Lima\Desktop\Goosley\site-goosley\src\lib\criminalidadefacial.ts`
- Create: `C:\Users\Henrique Lima\Desktop\Goosley\site-goosley\tests\criminalidadefacial.test.ts`
- Modify: `C:\Users\Henrique Lima\Desktop\Goosley\site-goosley\src\components\Navbar.tsx`
- Modify: `C:\Users\Henrique Lima\Desktop\Goosley\site-goosley\next.config.ts`
- Modify: `C:\Users\Henrique Lima\Desktop\Goosley\site-goosley\.dev.vars.example`

**Interfaces:**
- Consumes: `NEXT_PUBLIC_FACIAL_SIMILARITY_API_ORIGIN`, `NEXT_PUBLIC_TURNSTILE_SITE_KEY`, and the Task 5 public API contract.
- Produces: `scorePhoto(file: Blob, token: string) -> Promise<PublicScoreResponse>` and route `/criminalidadefacial`.

- [x] **Step 1: Write failing client utility tests**

```ts
test("scorePhoto sends an image body to the configured API and projects score fields", async () => {
  const score = await scorePhoto(new Blob(["jpeg"], { type: "image/jpeg" }), "token", fetchStub);
  assert.equal(score.aggregate_relative_percent, 96.4);
});

test("scorePhoto converts HTTP 429 and 503 into Portuguese actionable errors", async () => {
  await assert.rejects(() => scorePhoto(file, "token", rateLimitedFetch), /Muitas tentativas/);
});
```

- [x] **Step 2: Run client utility tests to verify they fail**

Run: `npm test -- --test-name-pattern="scorePhoto"` from `C:\Users\Henrique Lima\Desktop\Goosley\site-goosley`  
Expected: FAIL because the module does not exist.

- [x] **Step 3: Implement typed API client and the public page**

Use a client component for camera access. Render the Cloudflare Turnstile widget with the public site key and require a current token before analysis. Capture only when the user presses “Analisar foto”; support camera front-facing and file input. Show local preview, loading state, aggregate relative percentile, best cosine, FMR, distinctiveness and five result cards. Use response `image_url` resolved against the configured API origin. Keep explanatory copy in pt-BR and never describe the result as a probability or criminal trait.

- [x] **Step 4: Add navigation, CSP and environment example**

Add “criminalidade facial” to desktop and mobile navigation. Add a route-specific header that permits `camera=(self)` only for `/criminalidadefacial` while preserving the stricter global policy. Extend `img-src` and `connect-src` with the configured API origin and add both public API-origin and Turnstile-site-key variables to `.dev.vars.example` without secret values.

- [x] **Step 5: Run all Goosley checks**

Run: `npm test`  
Run: `npm run typecheck`  
Run: `npm run build`  
Expected: all commands PASS from `C:\Users\Henrique Lima\Desktop\Goosley\site-goosley`.

- [x] **Step 6: Record task result without committing**

Do not run `git commit`. Record changed files and verification output in the execution ledger.

### Task 7: Document local operation and perform final integration verification

**Files:**
- Modify: `README.md`
- Create: `docs/criminalidadefacial-cloudflare.md`
- Modify: `docs/superpowers/specs/2026-09-28-criminalidadefacial-cloudflare-design.md` only if implementation requires an explicit, evidenced deviation.

**Interfaces:**
- Consumes: Task 1–6 commands and public environment variable names.
- Produces: local release/build instructions, R2 upload checklist for the human operator, and documented non-deployment boundaries.

- [x] **Step 1: Write failing documentation-contract tests or assertions**

Add a lightweight test or command assertion that checks the documented release generator command creates `gallery-release.json` and that the container health endpoint responds once a local container is available.

- [x] **Step 2: Run the assertion to verify it fails before docs/code adjustment**

Run the new focused command with a missing output directory or inactive container.  
Expected: a clear failure that identifies the prerequisite.

- [x] **Step 3: Document developer and operator workflow**

Document Python 3.11 environment, release generation, Docker build/run, Worker dry-run, required Cloudflare resources/secrets by name, R2 upload performed by a human, Goosley environment setup and non-automatic deploy boundary. Do not document any secret value.

- [x] **Step 4: Run final verification**

Run: `.\.venv311\Scripts\python.exe -m pytest tests -q`  
Run: `npm test`, `npm run typecheck`, and `npm run build` from the Goosley repository.  
Run: `graphify update .` from `C:\Users\Henrique Lima\Desktop\Repositórios\ia-uspJailer` if `graphify` is available.  
Expected: all executable checks pass; unavailable external Cloudflare/Docker prerequisites are reported precisely.

- [x] **Step 5: Perform final diff review and record result without committing**

Review both working-tree diffs for public path leakage, accidental binary additions, secret values and semantic claims about criminality. Do not run `git commit`.
