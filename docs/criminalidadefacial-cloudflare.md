# Operação da aplicação pública de similaridade

Esta documentação descreve o caminho de publicação sem executar nenhuma ação
na conta Cloudflare. A rota pública no Goosley é `/criminalidadefacial`; o
serviço de inferência é o Worker separado em `criminalidadefacial/worker`.

## Semântica do resultado

`aggregate_relative_percent` e `best_relative_percent` são percentis empíricos
da galeria publicada. Eles não são probabilidade de identidade e não inferem
nem medem atributo criminal. A taxa estimada de falso match (`estimated_false_match_rate`)
é a cauda observada da distribuição leave-one-out da galeria. A foto de
consulta não é persistida pela página, Worker ou Container.

## Gerar a release WebP

No repositório `ia-uspJailer`, use o ambiente Python 3.11 já validado:

```powershell
.\.venv311\Scripts\python.exe scripts\build_criminalidadefacial_release.py
```

O comando cria `criminalidadefacial/release/gallery-release.json` e
`criminalidadefacial/release/references/*.webp`. Cada recorte de
`artifacts/aligned/` associado a `embedding_index >= 0` é convertido para WebP
de até 384 px e qualidade 72. A geração interrompe se um recorte elegível
estiver ausente e só publica o manifesto após terminar todas as imagens.

Verificação local da release:

```powershell
.\.venv311\Scripts\python.exe -m pytest tests\test_criminalidadefacial_release.py -q
Get-ChildItem criminalidadefacial\release\references -Filter *.webp | Measure-Object
```

Os binários da release são ignorados pelo Git e também excluídos do contexto da
imagem Docker: o Container precisa dos embeddings, não das miniaturas públicas.

## Recursos Cloudflare que o operador deve criar

Antes do primeiro deploy, um operador autorizado deve criar os buckets privados
R2 `criminalidadefacial-release` e `criminalidadefacial-references`, criar um
site Turnstile para `https://goosley.com.br`, e definir no Worker o segredo
`TURNSTILE_SECRET_KEY`. A chave pública correspondente pertence apenas ao
build do Goosley como `NEXT_PUBLIC_TURNSTILE_SITE_KEY`.

O arquivo `criminalidadefacial/worker/wrangler.jsonc` declara os bindings dos
dois buckets, o Container e os Durable Objects. Ele não contém ID de conta,
token ou segredo. O `RateLimitCounter` é um Durable Object SQLite, com janela
de 60 segundos e oito análises por IP; uma regra WAF adicional pode ser criada
pela equipe na conta.

## Upload humano para R2

Depois de conferir a release, envie primeiro o manifesto e depois todos os
WebP. Estes comandos escrevem no R2 e devem ser executados somente por um
operador autenticado e autorizado:

```powershell
npx wrangler r2 object put criminalidadefacial-release/gallery-release.json --file criminalidadefacial\release\gallery-release.json
Get-ChildItem criminalidadefacial\release\references -Filter *.webp | ForEach-Object {
  npx wrangler r2 object put "criminalidadefacial-references/references/$($_.Name)" --file $_.FullName
}
```

O Worker resolve o `match_id` no manifesto privado e entrega somente o WebP
associado. Não exponha a pasta da release por URL direta.

## Container e Worker

O Dockerfile instala as dependências CPU do ArcFace e baixa `buffalo_l` durante
o build, ainda como usuário não privilegiado. Assim o runtime pode manter
`enableInternet = false`. É necessário Docker Desktop ou mecanismo compatível
para construir a imagem:

```powershell
docker build -f criminalidadefacial\Dockerfile .
Set-Location criminalidadefacial\worker
npm install
npm test
npm run typecheck
npx wrangler deploy --dry-run --containers-rollout=none --config wrangler.jsonc
```

O último comando valida o bundle e bindings sem publicar nem criar imagem. Para
uma validação que inclua a imagem, remova `--containers-rollout=none` somente
quando o Docker estiver em execução. `wrangler deploy` efetivo é uma decisão
humana separada: ele pode publicar o Worker e iniciar rollout do Container.

## Build do Goosley

No repositório `C:\Users\Henrique Lima\Desktop\Goosley\site-goosley`, preencha
valores públicos no ambiente de build (não os versione):

```text
NEXT_PUBLIC_FACIAL_SIMILARITY_API_ORIGIN=https://<origem-do-worker>
NEXT_PUBLIC_TURNSTILE_SITE_KEY=<chave-publica-do-turnstile>
```

Em seguida, valide o site:

```powershell
npm test
npm run typecheck
npm run build
```

Essas variáveis são incorporadas pelo Next.js no build do cliente. A página só
ativa a análise após uma foto selecionada e um token Turnstile atual; falhas de
câmera, limite de taxa e indisponibilidade retornam mensagens acionáveis em
pt-BR.
