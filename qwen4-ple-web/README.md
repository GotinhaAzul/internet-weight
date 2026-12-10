# Qwen4: tabela de n-grams via HTTP, inferência local

Este patch separado para o llama.cpp mantém o GGUF principal no computador e lê
só trechos da tabela BF16. Não grava pesos remotos em disco, não precisa de
servidor próprio, não substitui o runtime do Gemma e não altera o método de hash do
Qwen4. O caminho em disco continua igual quando se passa um arquivo a `--ple`.

## Compilar e rodar

Requer compilador C++17, Git, CMake e headers do libcurl ≥ 7.85. Aponte `iw` para o clone do internet-weight. O script da raiz `bash build_llama.sh` automatiza a compilação.

```sh
iw=/caminho/do/internet-weight
git clone https://github.com/ggml-org/llama.cpp.git llama-ple-web
cd llama-ple-web
git checkout --detach 758aae5ae0839f5fffb3aafc3bfa3c1da98269b0
git apply "$iw/qwen4-ple-web/llama.cpp.patch"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_PLE_WEB=ON
cmake --build build --target llama-completion -j "$(nproc)"

table=https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/e16ce2d2a5dd6d30fbb0b65b53b98043a484ffce/ngram/Qwen4-35B-A3B-ngram-BF16.gguf
model=/caminho/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
build/bin/llama-completion -m "$model" --ple "$table" --no-warmup \
  -no-cnv -c 2048 -p 'Explique em uma frase o que é memória virtual.' -n 20
```

Se o segundo shard local for apenas a PLE, pode deixá-lo onde está: nesse
modo o runtime o ignora. Também pode testar sem ele. Preserve o nome numerado
do primeiro shard. Não use `-hf` para o modelo principal neste teste, pois
esse fluxo pode baixar os shards no cache do runtime. Para GPU, compile com
o backend da sua máquina e mantenha suas opções de offload do GGUF local.
O teste aqui foi em CPU.

Para o A/B no modelo completo, primeiro confira que o shard local da PLE é
**o mesmo BF16**. O segundo shard padrão de algumas builds IQ4_XS é IQ4_NL;
usá-lo como referência confundiria efeito da precisão com efeito da rede.
Use o mesmo prompt, seed, contexto e offload. Compare primeiro a geração com
`--temp 0`; depois, tempo do prompt e tokens/s. Faça uma rodada fria por
processo, sem reaproveitar cache de RAM entre os dois comandos.

## O que foi verificado

- **Vermelho:** o llama.cpp original falhou ao abrir o Qwen4 reduzido sem
  a PLE local, sem fazer leituras de rede.
- **Verde:** o mesmo grafo, com 11 tokens de prompt em dois microbatches e
  quatro passos de decode, teve **640 logits bit a bit iguais** aos com PLE
  local, e `llama-completion` gerou a mesma saída determinística.
- **Controle:** zerar as linhas no servidor alterou os logits. Um
  `Content-Range` incorreto ou uma resposta `200` em vez de `206` fez o
  decode falhar sem emitir logits. A PLE local foi removida para o teste web.
- **Tabela real:** 16 linhas esparsas da tabela de 40,96 GB do ISTA-DASLab
  bateram byte a byte com leituras independentes via curl (4.096 bytes úteis).
  Nesta VM, uma amostra fria com o cabeçalho, 16 linhas e repetição em RAM
  levou 9,72 s. Não é uma medição de geração do Qwen4 completo, e sim um
  sinal de que acesso direto ao CDN ainda precisa de otimização.
- **Ainda não medido:** geração e desempenho do Qwen4-35B-A3B completo no PC.

## Reproduzir o teste

No Linux, antes de aplicar o patch, compile uma baseline separada
(`cmake -S . -B baseline -DLLAMA_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release;
cmake --build baseline --target test-llama-archs -j 4`).
Use NumPy no Python, as bibliotecas compartilhadas padrão do llama.cpp,
e o mesmo CMake para compilar a versão com o patch como acima. A fixture
de pesos sintéticos já pertence ao upstream; o teste apenas separa sua PLE
e a converte para BF16.

```sh
src="$iw/qwen4-ple-web"
mkdir -p fixtures
baseline/bin/test-llama-archs -a '^qwen4exp$' -s 1 -o fixtures
baseline_lib="$PWD/baseline/bin"
web_lib="$PWD/build/bin"
c++ -std=c++17 -O2 -Iinclude -Isrc -Iggml/include "$src/decode.cpp" \
  -L"$baseline_lib" -Wl,-rpath,"$baseline_lib" -lllama -o decode-baseline
c++ -std=c++17 -O2 -DPLE_WEB_PROBE -Iinclude -Isrc -Iggml/include "$src/decode.cpp" \
  -L"$web_lib" -Wl,-rpath,"$web_lib" -lllama -o decode-web
PYTHONPATH=gguf-py python "$src/test_integration.py" fixtures/qwen4exp-moe.gguf \
  ./decode-web --baseline ./decode-baseline --completion build/bin/llama-completion --platform
python "$src/check_hf.py" ./decode-web
```

## Limites

A tabela precisa ser um GGUF BF16 separado, de origem confiável e, idealmente,
URL com revisão fixa. O leitor deduplica linhas, junta vizinhas, busca os
intervalos em paralelo e mantém até 16 MiB de **dados das linhas** em RAM por
modelo (metadados e buffers de trabalho são extras). Ele valida o tamanho e
`Content-Range`, além do ETag se fornecido, mas não tem manifesto criptográfico
independente por faixa. O servidor pode observar os offsets das linhas
derivados do texto; não é equivalente a rodar sem rede.
A busca direta não libera a próxima etapa do grafo até as linhas chegarem.
Vizinhas viram uma faixa só; diretamente numa CDN, linhas distantes ainda
podem exigir vários pedidos HTTP. O relay abaixo é opcional e faz um
pedido por lote de até 32 faixas.

## Relay opcional

Se você já hospeda a tabela em outro computador, inicie lá:

```sh
python3 qwen4-ple-web/relay.py /caminho/tabela-bf16.gguf
```

Para testar na mesma máquina use `--origin http://127.0.0.1:8765/table`.
Para acesso remoto, use um proxy HTTPS privado apontando para o relay e
passe a URL dele em `--origin` na TUI ou `--ple` no binário. Não exponha
o servidor Python diretamente à internet. Ele serve um único arquivo e
não executa o modelo; os pesos principais e toda a inferência seguem no
cliente. A CDN pública do Hugging Face continua como padrão, sem relay.

O teste de integração comparou o mesmo grafo com o protocolo de lote e
obteve **7 pedidos HTTP para 47 intervalos distintos**, com os mesmos
640 logits. Essa redução mede pedidos, não uma garantia de latência no
seu provedor.
