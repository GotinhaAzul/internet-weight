# Gemma 4 E4B IT com pesos pela web

O cálculo acontece na CPU; o servidor serve arquivos estáticos. A engine começa sem checkpoint local, lê trechos do safetensors oficial sob demanda e libera os pesos de cada camada depois de usá-los. Não grava pesos em disco nem recorre a um modelo local. Configuração e tokenizer passam por um diretório temporário; prompt, ativações e KV cache ficam no processo local.

## Rodar em Linux

Na raiz do repo, com Python 3.11+:

```sh
python -m venv .venv && . .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
mkdir -p .tmp .cache && export TMPDIR="$PWD/.tmp" XDG_CACHE_HOME="$PWD/.cache" HF_HOME="$PWD/.hf"
python engine.py generate --progress --prompt "Quanto é dois mais dois?"
```

A geração padrão pede um token, de forma determinística. Para conferir a leitura da origem sem carregar o PyTorch: `python engine.py probe`. É possível trocar a origem por um servidor estático que sirva os mesmos arquivos com `--base-url URL`. Ele precisa responder HTTP 206 com o intervalo exato; HTTP 200 não é aceito como alternativa. O padrão é a revisão fixada do checkpoint oficial no Hugging Face.

O Gemma E4B é denso. Mesmo um único token pode exigir vários GB de tráfego; o limite aqui é a combinação de banda, latência e CPU. A engine busca intervalos em paralelo, agrupando tensores adjacentes da camada em uso. A RAM não precisa guardar o checkpoint inteiro e não há cache persistente. A opção `--http-workers 1` permite comparar a mesma execução sem concorrência de rede.

A saída de diagnóstico inclui IDs gerados, tempo até o primeiro token (incluindo inicialização), tokens/s de ponta a ponta, pico de RAM residente e bytes/intervalos de checkpoint recebidos com sucesso. Como esta versão é CPU, a VRAM usada pela engine é zero.

## Comparar com o checkpoint local (opcional)

O download local não participa do comando web. Para testar o mesmo prompt com o backend independente do Transformers, usando a mesma revisão:

```sh
python reference.py "/caminho/para/gemma-4-E4B-it" --prompt "Quanto é dois mais dois?"
```

Esse comando é separado e precisa de RAM suficiente para o modelo local. Compare os IDs de token, não apenas o texto decodificado.

## Teste de integração

`python smoke_test.py` usa a CLI real e um servidor HTTP local para um Gemma 4 reduzido. Compara três tokens aos do Transformers, confirma que os contadores correspondem aos intervalos servidos e verifica que HTTP 404 e HTTP 200 fora do contrato falham sem produzir saída. Não substitui o teste do checkpoint oficial.

## A/B em BF16: ler uma camada à frente

Rode o mesmo prompt duas vezes, em processos novos. O primeiro comando mantém a leitura sob demanda sem prefetch. O segundo permite buscar **só a próxima camada** em paralelo com o cálculo da atual, sem alterar o checkpoint e sem cache em disco.

```sh
python engine.py generate --progress --prompt "Quanto é dois mais dois?"
python engine.py generate --progress --prompt "Quanto é dois mais dois?" --prefetch-next-layer
```

Compare `token_ids` e `checkpoint_bytes` primeiro; devem ser iguais. Depois compare `ttft_s`, `decoder_wait_s` (tempo esperando as páginas do decoder), `decoder_compute_s` (tempo executando suas camadas) e `peak_rss_bytes`. O prefetch pode aumentar o pico de RAM porque uma camada futura convive com a atual. Ele não cobre inicialização, tokenização ou a projeção de saída, então as duas métricas do decoder não somam o TTFT. `prefetched_ready` conta camadas que já estavam completas ao serem pedidas. Repita invertendo a ordem para reduzir o efeito de um cache aquecido na CDN.

O teste HTTP reduzido também roda os dois modos, verifica os mesmos IDs e os mesmos intervalos de bytes, e simula um 404 especificamente na camada buscada por antecipação.

O perfil abaixo é o recomendado. Nas últimas rodadas, o primeiro token saiu entre 3 min 41 s e 3 min 58 s, com pico de 2,02–2,06 GiB de RAM. Um candidato fez 3 min 30 s numa rodada e 3 min 51 s na repetição; não foi adotado. Na revisão oficial fixada, a engine lê o cabeçalho em um pedido. Em uma origem alternativa, continua usando o leitor genérico em dois pedidos.

```sh
OMP_NUM_THREADS=4 python engine.py generate --http-workers 8 --prefetch-next-layer --prefetch-depth 6 --prefetch-mib 1152 --decoder-page-mib 192 --head-page-rows 16384 --overlap-startup --embedding-mode merged --prefetch-auxiliary --progress
```

A profundidade controla o número máximo de blocos na fila antecipada, com teto padrão de 640 MiB para os pesos dessa fila. O perfil com profundidade 4, teto de 640 MiB, páginas de 128 MiB e 8.192 linhas na projeção final consumiu 1,28 GiB de RAM no pico e produziu o mesmo primeiro token. O limite de página controla a junção de intervalos contíguos do decoder. Veja os resultados, o consumo de RAM medido e a comparação entre amostras de rede em [MEDICOES.md](MEDICOES.md).

`--prefetch-auxiliary` lê os pesos auxiliares contíguos enquanto busca os embeddings e usa o mesmo pool HTTP. A etapa reserva até 64 MiB dentro do teto conjunto do prefetch. No teste oficial, os três pesos já estavam disponíveis quando o modelo os usou.

## Modo híbrido BF16: cerca de metade local

O modo web continua padrão. Para instalar **só uma parte dos pesos usados na geração de texto**, use a mesma divisão de páginas na preparação e na geração:

```sh
pages=(--http-workers 8 --decoder-page-mib 192 --head-page-rows 16384 --overlap-startup)
python engine.py warm --cache-dir .weights-cache --cache-mib 4430 "${pages[@]}" --progress
OMP_NUM_THREADS=4 python engine.py generate --cache-dir .weights-cache "${pages[@]}" \
  --prefetch-next-layer --prefetch-depth 6 --prefetch-mib 1152 --embedding-mode merged \
  --prefetch-auxiliary --progress
```

O orçamento é um **teto** de aproximadamente 4,65 GB. A engine escolhe páginas inteiras, dando prioridade à projeção de saída e depois a páginas do decoder, sem baixar o checkpoint completo. A proporção é relativa aos ~9,29 GB de pesos lidos no teste de texto BF16, não ao arquivo multimodal inteiro. O manifesto associa cada intervalo ao SHA-256 calculado quando foi recebido da revisão HTTP configurada. A leitura local valida o bloco no momento de uso, sem varrer o cache inteiro na inicialização. Um bloco cadastrado mas faltante ou corrompido volta à web e precisa bater com o hash registrado; gerar não regrava o cache. Intervalos que nunca foram baixados vêm da origem pinada por HTTPS. O manifesto local não é uma assinatura independente da origem. Use uma nova pasta para outro orçamento ou divisão de páginas.

Em stderr, `checkpoint_bytes` e `range_requests` contam apenas a origem web. `local_checkpoint_bytes`, `local_range_reads` e `local_cache_fallbacks` mostram o lado local.

### Teste oficial

Na VM de teste, o preparo instalou **4.530.278.944 bytes** em 41 blocos (teto de 4.329 MiB devido ao espaço disponível). A primeira geração leu esses mesmos blocos localmente com SHA-256 e buscou os **4.759.177.228 bytes** restantes via 59 pedidos HTTP. O primeiro token saiu em **155,34 s** e foi `Do` (ID `6294`), o mesmo do modo 100% web. Não houve fallback de blocos locais nessa rodada. A economia de tráfego de checkpoint naquela geração, após o preparo, foi de **48,77%**; não inclui tokenizer/configuração. O tempo do preparo é separado, e o cache da VM estava em um sistema de arquivos temporário em RAM, não no SSD do desktop. Veja os [dados brutos](benchmarks/bf16-hybrid.json).
