# Qwen4-35B-A3B: experts pela web

Este é o caminho usado na gravação. O programa busca os pesos por HTTP e
executa o modelo localmente. É uma prova de conceito, não uma recomendação
para substituir streaming de pesos via SSD.

## Rodar no Linux

Você precisa de Python 3 com `curses`, Git, CMake, compiladores C/C++ e
libcurl de desenvolvimento 7.85 ou mais recente. Use um ambiente de teste
com swap já desativado e RAM livre além do pico estimado do programa.
O launcher recusa ambientes com swap ativo.

Da raiz do repositório:

```sh
cd experiments/qwen4-web
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt

git clone --filter=blob:none https://github.com/ggml-org/llama.cpp
git -C llama.cpp checkout --detach 758aae5ae0839f5fffb3aafc3bfa3c1da98269b0
git -C llama.cpp apply --recount ../ple.patch
python apply_ple_retry.py llama.cpp/src/llama-ple-web.cpp
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DLLAMA_PLE_WEB=ON
cmake --build llama.cpp/build --target llama-completion -j4
cc -O2 -shared -fPIC -Illama.cpp/ggml/include qwen_expert_pager.c -ldl -o qwen_expert_pager.so

python iw.py --model qwen-sparse --source web \
  --prompt 'The capital of France is' --tokens 4 \
  --llama llama.cpp/build/bin/llama-completion --run-dir ./run-france \
  --threads 20 --range-gap-kib 768
```

A pasta de saída precisa ser nova. Na TUI, pressione **R** para iniciar.
O número **20** controla as leituras HTTP concorrentes; a inferência usou
quatro threads de CPU, contexto de 256 e temperatura zero. A opção de
768 KiB agrupa intervalos próximos para reduzir pedidos ao servidor;
ela pode transferir bytes extras e é desativada por padrão.

## Dados do teste filmado

- [Eventos de execução](evidence/events.jsonl) e [saída do modelo](evidence/stdout.txt).
- **2m54s** da tecla R ao primeiro token e **3m50s** até a TUI indicar conclusão.
  As três etapas após o primeiro token levaram **18,5 s por token**, em média.
  Os tempos dos eventos da CLI têm um ponto de partida diferente: o lançamento
  da CLI ocorreu depois da preparação dos pesos fixos.
- **5.724.315.648 bytes** de pico estimado. É uma estimativa do experimento,
  não o total de RAM exigido pelo sistema.
- O GGUF principal tem **13,39 GB**; cerca de **3,20 GB** foram preparados em
  RAM antes de executar. Durante a geração, a busca de experts transferiu
  **1,27 GB** em **3.202** intervalos planejados, incluindo bytes extras do
  agrupamento. A tabela n-gram BF16 é consultada separadamente, sob demanda,
  e não entra nessa soma. Nenhum arquivo de pesos foi gravado.
- Os pesos de origem são a [revisão fixa da quantização IQ2_S do ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/e16ce2d2a5dd6d30fbb0b65b53b98043a484ffce).
  O repositório não redistribui os pesos.

A velocidade depende da rede e da disponibilidade da hospedagem. O teste
de quatro tokens não mede qualidade de resposta nem desempenho sustentado
em uma conversa.
