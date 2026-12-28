# Aplicação pública de similaridade facial para Cloudflare

**Data:** 2026-09-28  
**Status:** aguardando revisão humana  
**Repositórios envolvidos:** `ia-uspJailer` e `C:\Users\Henrique Lima\Desktop\Goosley\site-goosley`

## Objetivo

Publicar no site Goosley uma página móvel em `/criminalidadefacial` que aceite
uma foto enviada ou capturada pela câmera e a compare, em tempo real, contra a
galeria de embeddings já produzida por este projeto. A página exibirá os cinco
candidatos mais próximos, com miniatura de referência, identificador e métricas
de similaridade.

O sistema compara vetores faciais de uma galeria definida. Ele não calcula nem
declara um atributo de criminalidade. Portanto, todos os nomes técnicos e
explicações da interface descrevem a saída como similaridade facial relativa à
galeria publicada, mantendo o caminho público solicitado como
`/criminalidadefacial`.

## Decisões e limites

- A página será pública; não depende de login do portal Goosley.
- O frontend é parte do `site-goosley`, implantado no Cloudflare Workers via
  OpenNext.
- A inferência ArcFace/InsightFace executa em um Cloudflare Container, não no
  navegador e não no runtime do Worker.
- O Worker da API é responsável por validar requisições, validar Turnstile,
  limitar taxa e encaminhar chamadas válidas ao Container.
- Fotos de consulta não são persistidas. Logs não registram corpo de requisição,
  embedding, foto ou identificador retornado.
- O projeto não fará deploy, criação de bucket, criação de domínio, configuração
  de segredo ou commit automaticamente.

## Arquitetura

```text
Navegador móvel
  └─ Goosley /criminalidadefacial (Next.js)
       └─ POST para API pública de similaridade
            └─ Worker Cloudflare: tamanho/MIME + Turnstile + rate limit
                 ├─ GET /api/reference/:id ────── R2 privado (WebP)
                 └─ POST /api/score ───────────── Container ArcFace
                                                     ├─ embeddings + manifesto
                                                     └─ resposta JSON sanitizada
```

O Worker e o Container são um serviço Cloudflare separado do Worker OpenNext do
Goosley. A página do Goosley chama sua origem HTTPS configurada por variável
pública de build. Isso evita acoplar código de Container ao entrypoint gerado
pelo OpenNext e mantém o serviço de inferência implantável e escalável de forma
independente.

O Worker usa o padrão de Container sem estado com instância aleatória. Cada
instância carrega a mesma release imutável de embeddings e pode reiniciar sem
perder estado. A configuração usará `startAndWaitForPorts()` antes da primeira
requisição e terá um endpoint `/health`. O Container terá saída para a internet
desabilitada, pois não precisa chamar serviços externos durante a inferência.

## Contrato da API

### `POST /api/score`

Entrada: um único JPEG, PNG ou WebP, com limite de bytes configurado, token
Turnstile e origem permitida do Goosley. A API rejeita corpo vazio, MIME não
permitido, imagem ilegível, múltiplas faces fora da política configurada e
qualquer foto que exceda o limite antes de iniciar o Container.

Saída bem-sucedida:

```json
{
  "ok": true,
  "best_cosine": 0.71,
  "best_relative_percent": 99.2,
  "aggregate_relative_percent": 96.4,
  "distinctiveness_percent": 82.1,
  "estimated_false_match_rate": 0.008,
  "match_strength": "raridade_alta_na_galeria",
  "top_matches": [
    {
      "match_id": 42,
      "subject_id": "identificador-publicado",
      "cosine": 0.71,
      "relative_percent": 99.2,
      "image_url": "/api/reference/42"
    }
  ],
  "warnings": []
}
```

Todos os valores percentuais são percentis empíricos da release da galeria. Não
são probabilidades de identidade. O endpoint de referência retorna somente a
miniatura WebP correspondente a um `match_id` válido; não aceita caminho de
arquivo e não expõe metadados além do conteúdo publicado.

Erros usam JSON sem detalhes internos: `400` para imagem inválida, `403` para
Turnstile inválido, `413` para corpo grande, `429` para taxa excedida e `503`
quando o Container não estiver disponível.

## Calibração do índice

O escore atual mistura melhor cosseno, top-k, densidade e percentil por pesos e
pisos fixos. Isso pode alterar a escala exibida sem uma mudança correspondente
nos embeddings. A nova calibração não mistura essas medidas.

1. Os embeddings continuam normalizados por L2 e a comparação básica continua
   sendo o cosseno.
2. Referências quase duplicadas formam um único grupo; candidatos do mesmo grupo
   não podem inflar um top-k.
3. Para cada referência `i`, calcula-se o maior cosseno leave-one-out contra
   outra identidade e outro grupo de duplicata. A coleção desses máximos forma a
   distribuição empírica de falsos matches.
4. `best_relative_percent` é o percentil empírico conservador do melhor
   cosseno da consulta nessa distribuição: a fração de máximos de falso match
   estritamente menores que ele. Por exemplo, 99 significa que o melhor
   candidato supera 99% dos máximos observados; empates não viram evidência de
   similaridade e, portanto, não são contados.
5. Para cada referência também é calculado o top-k ponderado leave-one-out,
   usando grupos distintos. `aggregate_relative_percent` é a CDF empírica do
   top-k ponderado da consulta contra essa distribuição equivalente. Assim ele
   mede a posição relativa do conjunto de candidatos, sem somar pesos
   arbitrários a medidas com semânticas distintas.
6. `estimated_false_match_rate` é a cauda empírica dos máximos de falso match
   que são maiores ou iguais ao melhor cosseno. Ela é exibida separadamente.
7. A densidade de vizinhos gera somente `distinctiveness_percent`, calculado
   como o percentil inverso da densidade leave-one-out. Ela não altera nenhum
   dos dois índices de similaridade.
8. Rótulos de destaque são definidos por faixas explícitas de FMR em
   configuração, nunca por um corte visual como `75%`.

As distribuições e seus quantis são gerados uma única vez na inicialização da
release e são incluídos em metadados versionados. Isso torna o cálculo
reproduzível e permite auditar a relação entre percentual mostrado e embeddings
reais.

## Release pública de imagens

A fonte é `artifacts/aligned/`, que contém 9.482 recortes alinhados associados
a embeddings válidos no `artifacts/embedding_manifest.csv`. Os caminhos das
fotos brutas no manifest apontam para uma localização histórica e não são
necessários para a release.

O gerador produzirá:

```text
criminalidadefacial/
  release/
    gallery-release.json
    references/
      000000.webp
      000001.webp
      ...
```

`release/` separa os binários gerados do código do serviço no mesmo diretório.
Cada WebP é convertido a partir do recorte alinhado correspondente, tem lado
máximo de 384 px e qualidade apropriada à web. `gallery-release.json` associa
`match_id`, `embedding_index`, `subject_id`, chave R2 e hashes da release de
embeddings e do manifesto. A validação falha se faltar um recorte para um
embedding elegível.

Os WebP e a release são enviados para um bucket R2 privado. O bucket não recebe
origem pública; somente o Worker entrega uma referência após validar o
identificador. Os binários continuam fora do Git, mas o gerador e o manifesto
de release são versionáveis e permitem reprodução determinística.

## Interface Goosley

A nova página usará a identidade visual do Goosley e conterá:

- captura pela câmera frontal e seleção de arquivo;
- prévia local sem upload automático contínuo;
- botão explícito para analisar a foto e estado visível de carregamento;
- cartão do índice agregado, melhor cosseno, percentil relativo e FMR;
- cinco cards de referência com WebP, identificador, cosseno e percentil;
- explicação curta da escala e mensagens acionáveis para foto inválida,
  Container indisponível e limite de requisições.

O CSP atual bloqueia câmera globalmente. A configuração passará a permitir
`camera=(self)` apenas na rota de similaridade, e `connect-src`/`img-src`
incluirão a origem da API de similaridade. A navegação pública receberá a aba
“criminalidade facial”.

## Segurança operacional

- O Worker aplica rate limit por IP no mecanismo persistente configurado para o
  serviço e as regras de rate limiting/WAF da Cloudflare complementam o limite
  na borda; um `Map` em memória não é usado como controle de produção.
- Turnstile é obrigatório em produção. As chaves ficam como segredos Cloudflare,
  nunca em `wrangler.jsonc`, no código ou no `.dev.vars` versionado.
- A API aplica `Cache-Control: no-store` à análise. As miniaturas usam cache
  público versionado pela release, sem cachear respostas de score.
- Os manifestos públicos não incluem caminhos locais, dados de origem ou
  embeddings.
- Uploads e previews de consulta permanecem apenas na memória da requisição e
  do navegador.

## Implementação e testes

No `ia-uspJailer`, serão adicionados o módulo de calibração, testes sintéticos,
gerador da release WebP, serviço Python do Container, Dockerfile e Worker
Cloudflare. No `site-goosley`, serão adicionados a página e componente cliente,
configuração da API/CSP e o item de navegação.

Os testes devem demonstrar:

1. percentis monotônicos para cossenos maiores;
2. duplicatas não alteram o top-k nem a distribuição de falsos matches;
3. índice agregado é calculado contra sua distribuição leave-one-out e não
   depende dos antigos pesos ou pisos;
4. toda referência elegível possui WebP e entrada de manifesto correspondente;
5. API rejeita tipos, tamanhos e tokens inválidos antes da inferência;
6. API nunca devolve embedding, caminho local ou erro interno;
7. página Goosley envia uma captura ou upload, renderiza respostas válidas e
   trata todos os códigos de erro previstos.

As verificações finais incluem os testes Python com `.venv311`, `npm run
typecheck`, `npm test` e `npm run build` no Goosley, mais a atualização de
`graphify update .` no repositório que contém Graphify. O ambiente `.venv`
existente usa Python 3.14 com NumPy 1.26.4 e não coleta testes; não será usado
para a verificação.

## Fora de escopo

- Treinar ou ajustar os pesos do ArcFace.
- Criar ou alterar conta, domínio, bucket R2, segredo, regra WAF, Turnstile ou
  deploy na Cloudflare.
- Persistir consultas, produzir decisões de identidade ou derivar qualquer
  atributo criminal de um rosto.
