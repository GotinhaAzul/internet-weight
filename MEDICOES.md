# Medições de paginação BF16

Checkpoint de trabalho iniciado em `92a3eaa`. Origem oficial na revisão registrada em `engine.py`. O ambiente de medição é a VM de nuvem, Python 3.12, PyTorch 2.11.0+cpu e Transformers 5.5.0.

Medição preliminar com oito intervalos da tabela de embeddings, repetidos na mesma ordem por configuração. A taxa é o total útil dividido pelo tempo de parede. Houve sobreposição com outros testes e possível aquecimento de cache da CDN entre rodadas. Os números orientam os próximos testes.

| MiB por intervalo | Workers | MiB úteis | Tempo (s) | MiB/s |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 1 | 32 | 120,50 | 0,27 |
| 4 | 4 | 32 | 38,83 | 0,82 |
| 4 | 8 | 32 | 11,20 | 2,86 |
| 16 | 1 | 128 | 112,91 | 1,13 |
| 16 | 4 | 128 | 61,88 | 2,07 |
| 16 | 8 | 128 | 11,38 | 11,25 |
| 40 | 8 | 320 | 15,93 | 20,09 |
| 40 | 4 | 320 | 30,57 | 10,47 |
| 40 | 8 | 320 | 29,56 | 10,82 |

O cabeçalho safetensors (281.048 bytes) levou 20,49 e 26,16 s em duas execuções. Para intervalos de 4 MiB com oito workers, a soma dos tempos até a resposta foi 86,46 s e a soma das leituras do corpo foi 2,13 s. Como os workers rodam em paralelo e intermediários podem aguardar dados antes de enviar os cabeçalhos, esses tempos descrevem a observação do cliente.

```sh
python bench_http.py --mib 16 --workers 1 4 8
python bench_http.py --mib 16 --workers 8 4 1
OMP_NUM_THREADS=4 python engine.py generate --http-workers 8 --prefetch-next-layer --progress
```

O teste HTTP reduzido manteve os IDs `[4, 4, 4]`, os intervalos e os casos de erro do baseline após a alteração de instrumentação. A execução oficial entrou na geração. Ainda falta medir primeiro token e equivalência oficial, comparar as fases com uma amostra representativa de tráfego HTTP e repetir os testes. As medições parciais ainda não estabelecem um platô.

## Inicialização

Medição dos mesmos quatro arquivos auxiliares, em ordem serial, paralela, paralela, serial. Os tempos foram 47,45 s, 11,61 s, 31,30 s e 47,02 s. A engine passou a buscar esses arquivos concorrentemente, respeitando `--http-workers`. O teste HTTP reduzido voltou a confirmar os mesmos três IDs, os mesmos intervalos de pesos e os erros esperados.

A variação das duas medições de 40 MiB com oito workers foi de 10,82 a 20,09 MiB/s. Isso ainda impede estimar um único limite de banda para a VM.

## Seis primeiros blocos do decoder oficial

PyTorch BF16 na CPU, quatro threads de cálculo e oito workers HTTP. A amostra começa antes do carregamento do bloco 0 e para após o cálculo do bloco 5. A busca antecipada foi limitada aos mesmos seis blocos nas duas execuções. As amostras ocorreram nessa ordem, com uma geração completa em paralelo. Os tempos excluem inicialização, embeddings e projeção final.

| Profundidade | Bytes HTTP | Tempo (s) | Espera (s) | Cálculo (s) | Pico RSS (bytes) | Bytes na fila, pico |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.143.108.620 | 107,90 | 107,76 | 0,104 | 958.627.840 | 212.364.290 |
| 4 | 1.143.108.620 | 69,47 | 69,33 | 0,104 | 1.269.100.544 | 584.662.022 |

A profundidade 4 reduziu o tempo de parede da amostra em 35,6% e aumentou o pico de RSS em cerca de 296 MiB. A banda útil observada subiu de 10,10 para 15,69 MiB/s. A fila experimental tem teto de 640 MiB de pesos. A camada em execução e a memória temporária de leitura, PyTorch e ativações entram no pico de RSS além da fila. O teste HTTP reduzido confirma paridade de IDs e igualdade do conjunto de intervalos nos modos sem prefetch, com profundidade 1 e com profundidade 4.

```sh
OMP_NUM_THREADS=4 python engine.py generate --http-workers 8 --prefetch-next-layer --prefetch-depth 4 --progress
```

## Páginas maiores e reutilização de conexões

A mesma amostra de seis blocos, com profundidade 4 e junção de intervalos adjacentes até 128 MiB, leu 1.143.108.620 bytes em 46,23 s. A espera do decoder foi 46,09 s, o cálculo levou 0,099 s e o pico de RSS foi 1.283.792.896 bytes. O pico da fila foi 584.662.022 bytes. Da inicialização ao fim do bloco 5, o contador passou de 48 para 37 requisições. A janela de seis blocos atingiu 23,58 MiB/s, uma redução adicional de 33,5% no tempo de parede ante o ensaio de 64 MiB com a mesma profundidade. A comparação é preliminar e inclui variação temporal da origem.

Em oito intervalos de 4 MiB, com oito workers, testamos `urllib`, cliente persistente HTTP/2, HTTP/2 reaproveitado e `urllib`, nessa ordem. Os tempos foram 14,34 s, 12,10 s, 11,39 s e 11,47 s. O ganho na rodada aquecida foi pequeno demais para justificar uma dependência adicional.

## Primeiro token oficial

Primeira geração completa confirmada no endpoint oficial. Prompt padrão `Quanto é dois mais dois?`, um token greedy, BF16, CPU, oito workers HTTP, quatro threads de cálculo, prefetch de uma camada e páginas de 64 MiB. A base dessa execução ainda buscava os metadados em série. A saída foi `Do`, ID **6294**. A execução começou sem checkpoint local, leu 9.289.456.172 bytes em 227 intervalos e levou 1031,90 s até o primeiro token, com pico de RSS de 1.175.408.640 bytes. A taxa bruta de um token foi 0,000969 token/s. A rodada teve sobreposição parcial com os ensaios menores.

O decoder esperou 736,78 s por dados e calculou em 0,708 s. A soma por worker de tempo até a resposta foi 2974,52 s, e a soma de tempo de leitura foi 682,33 s. O cabeçalho levou 19,83 s e metadados mais importação levaram 80,71 s. Esses números mostram que o cálculo do decoder é uma parcela pequena da execução. A taxa global de aproximadamente 8,59 MiB/s ainda deixa margem ante os ensaios de intervalos maiores na mesma origem.

A comparação de ponta a ponta com a próxima configuração consta na seção abaixo.

## Comparação ponta a ponta

Mesmos prompt, revisão BF16, oito workers HTTP, quatro threads locais, uma saída greedy. As duas execuções emitiram `Do` (ID **6294**) e leram **9.289.456.172 bytes**. A comparação inclui a busca concorrente de metadados, páginas e profundidade de prefetch. A primeira rodada coincidiu parcialmente com as amostras menores.

| Configuração | TTFT (s) | Token/s de ponta a ponta | Requisições | Pico RSS (bytes) | Espera do decoder (s) | Cálculo do decoder (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 camada, 64 MiB | 1031,90 | 0,000969 | 227 | 1.175.408.640 | 736,78 | 0,708 |
| 4 camadas, 128 MiB | 538,21 | 0,001858 | 161 | 1.373.102.080 | 321,38 | 1,507 |

A queda de TTFT observada foi de **47,8%**. Na segunda rodada, a fila antecipada atingiu 584.662.022 bytes, a taxa útil global foi 16,46 MiB/s e o cabeçalho mais metadados/importação consumiram 47,66 s. O decoder teve 13 camadas antecipadas prontas quando solicitadas. O cliente acumulou 2039,98 s de espera até a resposta e 754,05 s de leitura do corpo, somados por worker. Essas somas incluem sobreposição e espera de CDN/proxy. O teste comparou as duas configurações com pesos oficiais via web. A comparação com a cópia do desktop ainda está pendente.

## Comparação com a banda útil da mesma origem

A reprodução sem cálculo dos mesmos 1.143.108.620 bytes dos blocos 0 a 5 levou 34,46 s com páginas de até 128 MiB (12 intervalos, 31,63 MiB/s) e 26,52 s com páginas de até 192 MiB (7 intervalos, 41,11 MiB/s). O primeiro caso preserva o conjunto exato de intervalos do ensaio com cálculo de 46,23 s. A reprodução agenda até oito requisições imediatamente. A engine respeita a fila antecipada e a ordem do cálculo, de modo que a diferença mede margem nas condições observadas, junto com a variação do endpoint.

A leitura de uma janela de 640 MiB da tabela de saída, com oito workers, levou 54,30 s em 16 intervalos de 40 MiB e 15,27 s em oito intervalos de 80 MiB. A segunda sequência veio logo depois da primeira. As taxas úteis foram 11,79 e 41,91 MiB/s. Isso justifica avaliar páginas maiores, sem atribuir a diferença toda ao tamanho de página em um único par de amostras.

```sh
python bench_decoder_network.py
```

Com cálculo local nos mesmos seis blocos, páginas de até 192 MiB levaram 45,57 s, contra 46,23 s na rodada anterior de 128 MiB. Foram os mesmos 1.143.108.620 bytes. A espera caiu para 45,22 s, o cálculo somou 0,311 s e o pico de RSS subiu de 1.283.792.896 para 1.465.647.104 bytes. A redução de 0,66 s nessa amostra é pequena ante a variabilidade da rede. A diferença entre 26,52 s no replay de rede para 192 MiB e 45,57 s com cálculo sugere margem no agendamento de pedidos sob o limite de memória. A terceira geração completa testou essas páginas junto com uma projeção de saída maior.

## Terceira geração oficial

Profundidade 4, página de até 192 MiB no decoder e 16.384 linhas (80 MiB) na projeção final. O mesmo prompt reproduziu **6294** (`Do`) e os mesmos **9.289.456.172 bytes**. A rodada levou **552,54 s** (0,001810 token/s de ponta a ponta), com 107 requisições HTTP e pico de RSS de 1.755.045.888 bytes. O decoder esperou 335,12 s e calculou em 0,988 s. Os embeddings consumiram 46,40 s, e a projeção final esperou 68,40 s e calculou em 0,952 s. Cabeçalho, metadados e importações somaram 58,28 s. A fila de pesos atingiu 584.662.022 bytes.

Em relação à rodada de 128 MiB, houve 54 requisições a menos, mas o TTFT observado aumentou 14,33 s e o pico de RSS cresceu cerca de 364 MiB. Até a terceira rodada, a melhor configuração completa era 128 MiB no decoder com profundidade 4 e 8.192 linhas na saída. As opções maiores permanecem disponíveis para comparação sob outras condições de rede.

## Aumentar a fila dentro de um teto explícito

Nos seis blocos oficiais, com página de 192 MiB, profundidade 6 e teto de 1.152 MiB, os mesmos 1.143.108.620 bytes foram processados em **24,17 s** (45,11 MiB/s). A espera somou 23,82 s e o cálculo 0,229 s. A fila atingiu 1.143.108.620 bytes e o pico de RSS foi 2.013.704.192 bytes. A fila de 640 MiB havia rodado a mesma amostra em 45,57 s, com pico de 1.465.647.104 bytes.

A variação observada de 24,17 s com cálculo para 26,52 s no replay somente HTTP é compatível com saturar a origem nessa amostra. Para validar a fila maior no caminho completo, a quarta rodada manteve as páginas de 192 MiB e a projeção de 80 MiB da terceira rodada e mudou somente o limite da fila e sua profundidade.

## Geração completa com fila de 1.152 MiB

Profundidade 6, fila limitada a 1.152 MiB, páginas de 192 MiB e projeção em 16.384 linhas. A engine produziu **6294** (`Do`) pela quarta vez, com os mesmos **9.289.456.172 bytes** em **107 requisições**. O TTFT caiu para **418,59 s** e a taxa de ponta a ponta foi **0,002389 token/s**. O pico de RSS foi **2.073.870.336 bytes** (1,93 GiB) e a fila atingiu **1.143.108.620 bytes**. A execução usou CPU, com 0 bytes de VRAM. O ganho observado foi de 59,4% contra a primeira rodada e 24,2% contra a terceira. As rodadas ocorreram em sequência e a latência do endpoint variou.

| Fase medida | Tempo (s) |
| --- | ---: |
| Cabeçalho | 23,28 |
| Metadados e importações | 16,18 |
| Construção do modelo | 0,10 |
| Embeddings, leitura incluída | 68,17 |
| Espera pelas páginas do decoder | 190,79 |
| Cálculo do decoder | 1,68 |
| Espera pela projeção de saída | 41,61 |
| Cálculo da projeção de saída | 1,03 |

As fases acima são parciais. Há tempo adicional fora desses medidores, incluindo carregamento de módulos auxiliares. O cliente acumulou 1.496,66 s até a resposta HTTP e 667,86 s de leitura do corpo, somados por worker. A taxa útil global foi 21,16 MiB/s. O decoder completo movimentou aproximadamente 39 MiB/s durante suas fases medidas, próximo dos 41,11 MiB/s do replay dos seis primeiros blocos. Esses resultados sustentam a proximidade do limite da origem no decoder, para a configuração medida. O TTFT global ainda inclui a latência dos pedidos e a inicialização. A capacidade física da conexão e um platô global seguem sem confirmação. A referência local oficial do desktop ainda não foi executada neste ambiente. A paridade medida cobre quatro primeiros tokens idênticos entre configurações oficiais e três tokens do teste reduzido comparado com Transformers.

```sh
OMP_NUM_THREADS=4 python engine.py generate --http-workers 8 --prefetch-next-layer --prefetch-depth 6 --prefetch-mib 1152 --decoder-page-mib 192 --head-page-rows 16384 --progress
```

## Inicialização e embeddings

O ensaio de inicialização usou a mesma VM, revisão oficial, quatro arquivos auxiliares e até oito workers. Em ordem A–B–B–A, o modo serial (cabeçalho seguido de metadados concorrentes) levou 44,47 e 33,83 s. Ao sobrepor cabeçalho e metadados no mesmo pool, levou 17,43 e 38,48 s. A média caiu de 39,15 para 27,95 s. A sobreposição ganhou em uma comparação e perdeu na outra.

Nos embeddings, o prompt padrão usou 11 IDs únicos. Medimos apenas as leituras das duas tabelas e conferimos o SHA-256 de cada linha. As duas repetições de cada variante ocorreram em ordem direta e inversa.

| Agendamento | Tempo de parede (s) | Requisições | Bytes |
| --- | ---: | ---: | ---: |
| Uma tabela por vez | 70,86 / 67,21 | 22 | 292.864 |
| Fila compartilhada | 48,74 / 56,55 | 22 | 292.864 |
| Fila compartilhada e junção de intervalos | 48,49 / 38,06 | 18 | 292.864 |

O tempo médio caiu de 69,04 para 43,27 s. Para esse prompt as linhas agrupadas eram contíguas e os hashes e bytes ficaram iguais. Em outros prompts o agrupamento permite lacunas de até 32 KiB e limita cada intervalo mesclado a 128 KiB, com no máximo oito leituras pendentes no perfil testado. Na melhor repetição, a soma por worker do tempo até a resposta foi 226,66 s e a leitura dos corpos somou 0,043 s. O custo observável dessa etapa concentra-se na espera pelo começo da resposta, incluindo CDN e intermediários.

```sh
python bench_startup.py
```

O teste HTTP reduzido com prompt contendo IDs adjacentes e repetidos passou com a mesma saída da referência local, duas requisições a menos e o mesmo total de bytes. O ensaio oficial usa `--overlap-startup --embedding-mode merged` no perfil mais rápido anterior, com as mesmas opções de decoder e projeção.

## Geração oficial com startup sobreposto e embeddings agrupados

Foi executada uma rodada completa da combinação escolhida nos microbenchmarks. Ela manteve o perfil anterior do decoder e da projeção. O mesmo prompt gerou `Do` (ID **6294**) com **9.289.456.172 bytes** do checkpoint em **103 requisições**. O TTFT foi **381,20 s**, uma queda observada de **8,9%** em relação a 418,59 s. A taxa de ponta a ponta foi 0,002623 token/s (23,24 MiB/s úteis de checkpoint) e o pico de RSS foi **1.953.595.392 bytes** (1,82 GiB), com CPU e 0 bytes de VRAM. A fila do decoder atingiu 1.143.108.620 bytes, abaixo do teto de 1.152 MiB.

| Fase medida | Tempo (s) |
| --- | ---: |
| Inicialização em tempo de parede | 21,80 |
| Tokenização e construção do modelo | 0,16 |
| Embeddings, incluindo leitura | 38,76 |
| Espera por pesos auxiliares | 53,24 |
| Espera pelas páginas do decoder | 213,21 |
| Espera pela projeção final | 51,01 |
| Cálculo medido do decoder, módulos auxiliares e projeção | 2,65 |
| Restante até o primeiro token | 0,36 |

O cabeçalho levou 19,19 s e metadados mais importação levaram 19,40 s. Esses tempos se sobrepõem no total de inicialização. Os embeddings repetiram as 18 requisições e 292.864 bytes do microbenchmark. Antes da alteração, a mesma etapa havia levado 68,17 s. As esperas do decoder e da projeção subiram nesta rodada, apesar de suas configurações iguais, o que limita a atribuição causal do delta global de TTFT.

A espera HTTP responde pela maior parte do TTFT. Os pedidos pequenos de embeddings são limitados pelo tempo até a resposta. Os blocos grandes atingiram cerca de 35 a 39 MiB/s nas últimas duas gerações, frente a 41,11 MiB/s no replay dos seis blocos oficiais. A instrumentação agora identifica mais 53,24 s de espera por pesos auxiliares, incluindo projeção de entradas por camada e normalizações. A projeção final consumiu 51,01 s de espera e 0,81 s de cálculo. A origem HTTP e seus intermediários são o gargalo observado. O platô global limitado apenas pela capacidade física da conexão segue inconclusivo. O checkpoint local de desktop segue pendente como referência independente.

```sh
OMP_NUM_THREADS=4 python engine.py generate --http-workers 8 --prefetch-next-layer --prefetch-depth 6 --prefetch-mib 1152 --decoder-page-mib 192 --head-page-rows 16384 --overlap-startup --embedding-mode merged --progress
```

## Agrupamento dos pesos auxiliares

O checkpoint oficial guarda três pesos auxiliares em intervalos contíguos. São a normalização final, a projeção das entradas por camada e a normalização dessa projeção. O ensaio fez as três variantes em ordem direta e inversa no mesmo endpoint, com verificação de SHA-256 de cada tensor. As variantes leram exatamente 55.055.872 bytes.

| Agendamento | Requisições | Parede (s) |
| --- | ---: | ---: |
| Serial, como no caminho anterior | 3 | 64,25 / 59,89 |
| Três intervalos concorrentes | 3 | 19,35 / 15,27 |
| Intervalos contíguos unidos | 1 | 17,88 / 22,51 |

A junção reduziu para um pedido com o mesmo payload. As amostras não apontam redução de tempo frente a três pedidos concorrentes. O perfil seguinte testa a junção antecipada, que ocupa um worker do mesmo pool enquanto os embeddings são lidos. O teste HTTP reduzido manteve os tokens e o total de bytes, economizou dois pedidos por passagem e confirmou o erro 404 da página auxiliar.

```sh
python bench_aux_head.py auxiliary
python bench_aux_head.py head
```

### Validação oficial da antecipação

Uma geração oficial comparou o perfil de 381,20 s ao mesmo perfil acrescido de `--prefetch-auxiliary`. O token **6294** (`Do`) e os **9.289.456.172 bytes** do checkpoint permaneceram iguais. O TTFT medido caiu para **310,50 s** (−18,5%), com **101 requisições** ante 103 e pico de **2.151.636.992 bytes de RSS** (2,00 GiB), ante 1,82 GiB. A taxa de ponta a ponta foi 0,003221 token/s e 28,53 MiB/s úteis de checkpoint.

Os três pesos já estavam prontos ao uso. A espera auxiliar caiu de **53,24 s para cerca de 0,000014 s**. A leitura antecipada reservou 55.055.872 bytes e o pico da fila conjunta foi 1.143.113.740 bytes, abaixo do teto de 1.152 MiB. Os heads e decoders usaram as mesmas configurações. Nesta rodada, os embeddings incluindo espera levaram 55,23 s, ante 38,76 s no perfil anterior, e a espera do decoder caiu de 213,21 s para 195,12 s. Essas variações impedem atribuir toda a diferença de TTFT à antecipação. O contador de embeddings da rodada também capturou a conclusão do pedido auxiliar concorrente. Ao descontá-lo, foram as mesmas 18 requisições e 292.864 bytes dos embeddings. O contador foi ajustado para registrar os bytes na própria etapa e passou pelo teste HTTP reduzido com a antecipação ativa.

### Replay exato da projeção final

O replay usou os mesmos 16 intervalos de 80 MiB da projeção final oficial, com até oito pedidos em voo e 1.342.177.280 bytes por rodada. As configurações foram repetidas em ordem inversa.

| Agendamento no replay | Tempo (s) | Banda útil (MiB/s) |
| --- | ---: | ---: |
| Janelas fixas | 53,23 / 51,95 | 24,05 / 24,64 |
| Reposição por pedido concluído em ordem de consumo | 34,44 / 35,35 | 37,17 / 36,20 |

No caminho oficial atual a projeção esperou **36,07 s** e calculou em **1,12 s**, já dentro da faixa vista no replay de melhor resultado. Nas janelas fixas o tempo somado até as respostas foi 288,99–306,68 s, ante 161,17–163,68 s na reposição, com leituras de corpo somadas próximas (112–120 s). A diferença entre amostras envolve a espera no caminho HTTP. O limite observado é o da origem e de seus intermediários nas condições testadas. O experimento não mede a capacidade física da conexão.

No pico da fila do decoder sobravam cerca de 62 MiB dos 1.152 MiB, menos que uma página de 80 MiB do head. Uma antecipação antes de o decoder terminar exigiria contar os dois estágios no mesmo teto e esperar a liberação de espaço. O replay isolado não determina o ganho dessa sobreposição.

```sh
python bench_aux_head.py head
python bench_aux_head.py head --reverse
```

A paridade com o checkpoint local do desktop segue pendente. A rodada oficial verificou o mesmo primeiro token entre os dois perfis da engine.

## Último A/B/A: antecipar decoder e cobrir lacunas dos embeddings

Na mesma VM e origem, três processos novos foram executados em sequência: candidato, perfil mantido, candidato. Os processos não compartilhavam cache de pesos local. O aquecimento e a variação da origem não foram controlados. O candidato experimental `76c60f8` ligou `--early-decoder` e `--embedding-mode wide`; o código publicado continua com o perfil anterior, porque a vantagem do candidato não se repetiu. O teste HTTP reduzido devolveu os mesmos três tokens com o candidato. Veja os [registros brutos](benchmarks/bf16-frontier.json).

| Ordem / perfil | TTFT (s) | ID | Bytes | Pedidos | Pico RSS (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1. Candidato | 209,56 | 6294 | 9.290.761.772 | 99 | 2,06 |
| 2. Mantido | 221,27 | 6294 | 9.289.456.172 | 101 | 2,02 |
| 3. Candidato | 230,52 | 6294 | 9.290.761.772 | 99 | 2,05 |

O candidato reduziu os pedidos de embeddings de 18 para 16, lendo 1.305.600 bytes a mais para cobrir lacunas, e antecipou seis blocos ainda dentro do teto de fila. No replay A–B–B–A só dos embeddings, o perfil mantido levou 24,08/27,41 s e o agrupamento mais largo 8,45/20,96 s, com hashes idênticos nas linhas úteis. Um pedido HTTP de dois intervalos disjuntos no endpoint fixado devolveu 416; não foi adotado. Apesar do melhor tempo isolado, a média do candidato foi 220,04 s, apenas 1,23 s abaixo da referência da mesma sessão, com pico de RAM ligeiramente maior.

No perfil mantido, o cálculo cronometrado do decoder, da projeção final e dos módulos auxiliares somou 1,96 s de 221,27 s (menos de 1%). As maiores esperas foram no decoder (145,54 s) e na projeção final (38,78 s). Os dados sustentam um platô prático para as variantes testadas nesta origem HTTP, não um limite físico da conexão: a latência antes do corpo das respostas e a variação da origem continuam visíveis. O teste com a cópia local do desktop não foi executado.

## Um pedido para o cabeçalho da revisão fixada

No endpoint oficial, a revisão imutável tem 281.048 bytes de prefixo e cabeçalho. Uma leitura HTTP 206 exata substitui as duas leituras dependentes, sem trazer bytes extras. Origens personalizadas continuam lendo o prefixo e o corpo separadamente. O teste reduzido usou um servidor HTTP de verdade: falhou com o código anterior porque houve dois pedidos e passou com o novo código, preservando os três IDs e todos os bytes de checkpoint.

O microbenchmark A–B–B–A, com os metadados baixados concorrentemente, obteve **12,11 / 10,27 s** no modo de dois pedidos e **6,21 / 5,67 s** no modo de um pedido. Os hashes do cabeçalho analisado e dos quatro metadados foram idênticos em todas as rodadas. A geração oficial repetiu o ID **6294** (`Do`) com **9.289.456.172 bytes**, agora em **100 pedidos**, e pico de **2,06 GiB** de RAM. O cabeçalho levou **7,95 s** e o TTFT da rodada foi **237,59 s**. O perfil anterior havia feito **221,27 s** na mesma sessão geral. A espera do decoder subiu de 145,54 para 171,87 s, por isso não atribuímos uma melhora de TTFT ponta a ponta à mudança. Mantivemos a redução reproduzida na etapa inicial, que mantém os bytes e evita um pedido dependente na origem fixada.

Para o caminho validado, a CPU mediu menos de 2 s de cálculo nas fases do decoder, dos módulos auxiliares e da projeção nas duas últimas rodadas do perfil recomendado. O ganho restante não está demonstrado no código local: passa por vazão, latência e comportamento da conexão com a origem. Testes com outra origem ou com a conexão do desktop serviriam para separar esses efeitos. Os resultados acima não demonstram saturação da capacidade física da Internet.
