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
