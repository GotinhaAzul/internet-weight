# Guia dos outros modos

Para o experimento Qwen que pagina experts pela web, veja a [receita da demonstração](experiments/qwen4-web/README.md). Este guia descreve o launcher principal e seus outros backends.

Para conversar sem guardar pesos em disco, veja [Web Chat: Gemma 4 E2B Q4 pela web → RAM](WEB-CHAT.md).

Protótipo de inferência local com pesos em disco, RAM ou na web. O caminho
principal usa **llama.cpp e GGUF**. O experimento Gemma 4 BF16, que busca os
pesos densos por HTTP, continua disponível pela mesma TUI como backend separado.

## Começar no Linux

Requer Git, compilador C/C++, CMake, libcurl-dev ≥ 7.85 e Python 3 com curses.
Compile uma vez; depois só é preciso o GGUF local.

```sh
bash build_llama.sh cpu              # ou cuda, hip, vulkan, metal
python3 iw.py
```

A TUI abre em **llama.cpp / disco / CPU**. Selecione o GGUF ou já passe o
caminho: `python3 iw.py --path /caminho/modelo.gguf`. Use as setas e Enter para
editar, R para rodar, L para alternar saída/log, PgUp/PgDn para navegar,
Esc para cancelar e Q para sair. Ctrl+U limpa um campo em edição.

O painel mostra **a operação atual**, o tempo nela e o total. No Gemma
paginado, distingue embeddings, leitura e execução de uma camada e projeção
dos logits. No llama.cpp, mostra carregamento, prompt, decodificação e espera
por linhas PLE quando aplicável. **D** alterna painel em tela cheia;
**L** alterna a saída e o log.

- **Rede:** bytes de pesos recebidos, MiB/s recente, requisições em andamento
  quando o backend reporta e gráfico dos últimos segundos.
- **Geração:** tokens/s, tempo até o primeiro token, progresso até o limite
  configurado e gráfico de tokens produzidos por intervalo.
- **ETA:** em Web → RAM, usa o tamanho conhecido do GGUF. Durante a geração,
  estima o tempo até o limite de tokens (o modelo pode terminar antes).
  Não há ETA para a primeira resposta no BF16 paginado nem para um download
  parado ou sem amostras suficientes.
- **Recursos:** RAM do processo, CPU e I/O físico no Linux; VRAM quando
  disponível. O llama.cpp reporta VRAM global da GPU; PyTorch, pico do
  processo. Métricas indisponíveis ficam como **—**.

Se já compilou o llama.cpp deste projeto, rode `bash build_llama.sh` novamente
com o backend de antes para habilitar os novos eventos nativos. A atualização
aplica só o patch de telemetria, sem apagar seu checkout.

Para reproduzir o painel em um terminal real com servidor HTTP de teste:
`python3 smoke_test.py --dashboard`, no ambiente virtual do Gemma.

| Backend | Disco | RAM | Web |
| --- | --- | --- | --- |
| llama.cpp | GGUF por mmap, PLE em demanda | GGUF residente; precisa caber na memória | Qwen4: GGUF principal local, somente tabela BF16 na web |
| Gemma 4 E4B Q4 (llama.cpp) | GGUF Q4 local por mmap | GGUF Q4 local residente | GGUF Q4_0 verificado, colocado em RAM antes de inferir (Linux) |
| Gemma 4 E4B BF16 | safetensors e metadados locais | cache limitado em RAM, acima de disco, web ou híbrido | pesos por HTTP, com opção de cache persistente de uma parte |

**CPU e GPU são escolhas independentes.** Com a PLE remota do Qwen4,
também dá para escolher o GGUF principal mapeado do disco ou residente na
RAM (`--backbone ram`). No llama.cpp, selecione GPU para
usar o binário compilado com esse backend; há controle de camadas na GPU,
especialistas MoE na CPU e tamanho do cache de especialistas em VRAM. O
Gemma por HTTP usa PyTorch; precisa das [dependências](requirements.txt) e,
para GPU, de um PyTorch com backend compatível com BF16. O launcher usa
`.venv/bin/python` automaticamente quando o Python atual não as tem.
GPU não foi validada nesta VM. Não há fallback silencioso quando você solicita GPU e
não existe um backend disponível.

### Exemplos reproduzíveis

```sh
# GGUF local, CPU
python3 iw.py run --source disk --path /modelos/meu.gguf --prompt 'Oi' --tokens 32

# Qwen4: arquivo principal local e tabela n-gram na web, sem baixar a tabela
python3 iw.py --source web --path /modelos/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf

# Gemma 4 E4B Q4_0, direto da web para RAM no Linux
python3 iw.py --model gemma-q4 --source web

# Gemma 4 E4B Q4 já no disco, sem rede
python3 iw.py --model gemma-q4 --source disk --path /modelos/gemma-4-E4B-it-Q4_0.gguf

# Gemma BF16 remoto, com até 512 MiB reaproveitados na RAM (instale requirements.txt antes)
python3 iw.py --model gemma --source web --ram-mib 512

# Gemma offline: pasta com model.safetensors, configuração, tokenizer e template
python3 iw.py --model gemma --source disk --path /modelos/gemma-4-E4B-it
```

### Gemma 4 E4B Q4

Escolha **Gemma 4 E4B Q4** na TUI (ou `--model gemma-q4`). O preset
[Q4_0 da ggml-org](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF/blob/51db8454ac67b58ed848e54d4111be2ad16ba4bf/gemma-4-E4B-it-Q4_0.gguf)
tem 4,59 GB e usa o mesmo llama.cpp do projeto. Localmente, informe o
caminho do seu GGUF Q4. Na opção **Web → RAM**, ele baixa e verifica com
SHA-256 o GGUF inteiro **antes** de inferir, sem criar arquivo de pesos no
SSD. Precisa de cerca de 5 GiB livres como ponto de partida (mais se
aumentar o contexto); o SO ainda pode usar swap. Esse modo não é a
paginação HTTP do BF16. O download começa de novo a cada execução.
Para testar falha de integridade e retomada com um servidor HTTP local,
rode `python3 test_web_gguf.py`.

O Gemma híbrido usa o mesmo layout no preparo e na geração. Escolha **Disco
+ Web**, informe uma pasta de cache e tecle **W**; o limite padrão é 4430 MiB.
Em scripts, use `python3 iw.py warm --model gemma --source hybrid --path .weights-cache --cache-mib 4430`.
O cache em RAM não persiste entre execuções. Prefira um orçamento que deixe
RAM livre para o KV cache, os buffers e o sistema.

### Evidência e limites

- No Qwen4 reduzido, **640 logits idênticos bit a bit** (tabela local vs.
  web); a CLI produziu a mesma saída em disco, RAM e PLE remota. O teste
  de terminal real viu métricas enquanto o llama.cpp ainda gerava.
- O [relay opcional](qwen4-ple-web/README.md#relay-opcional) juntou 47
  intervalos em **7 pedidos HTTP** na fixture Qwen4, com os mesmos logits.
  Sem relay, a CDN pública continua funcionando com HTTP Range paralelo.
- No Gemma reduzido, o cache de RAM cortou de **28 para 14 pedidos** sem
  mudar os tokens. O modo disco + RAM rodou sem solicitações à origem.
- São testes de integração, não números de desempenho do IQ4_XS completo
  ou de GPU. Para o primeiro token oficial do Gemma BF16 e os resultados
  anteriores, veja [MEDICOES.md](MEDICOES.md). Para reproduzir, veja
  [EXPERIMENTO.md](EXPERIMENTO.md) e [o guia do patch](qwen4-ple-web/README.md).
- **Não é um leitor web genérico de GGUFs.** Só o Gemma BF16 pagina os pesos
  densos durante a geração; o Qwen4 busca a PLE sob demanda e o Q4 carrega
  o arquivo inteiro em RAM antes de inferir.
  Para paginação de experts, veja o [experimento do Qwen](experiments/qwen4-web/README.md).

Para coletar eventos JSON junto do log sem abrir a TUI, use
`IW_TELEMETRY=1 python3 iw.py run …`. Em uma comparação controlada, mantenha
prompt, contexto, precisão da tabela e offload iguais; compare o primeiro
token, a taxa depois do primeiro token e os bytes movidos.
