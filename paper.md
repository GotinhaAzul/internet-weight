

# **Remote Weight Paging: virtualização de parâmetros neurais através de streaming pela internet para inferência local de modelos de grande escala**

*Remote Weight Paging: Internet-Based Neural Parameter Virtualization for Local Inference of Large-Scale Language Models*

**Tipo:** artigo teórico de arquitetura de sistemas\
**Natureza:** proposta conceitual, sem validação experimental

## **Resumo**

A crescente escala dos modelos de linguagem impõe requisitos de armazenamento e memória que limitam sua execução em dispositivos computacionais convencionais. Embora arquiteturas esparsas, particularmente *Mixture of Experts* (MoE), permitam dissociar parcialmente a quantidade total de parâmetros do custo computacional por token, a distribuição dos pesos permanece uma barreira para a democratização da inferência local.

Este trabalho propõe o **Remote Weight Paging (RWP)**, uma arquitetura de inferência baseada na virtualização de parâmetros neurais, na qual pesos imutáveis são hospedados em servidores remotos e transferidos dinamicamente para dispositivos locais conforme sua necessidade computacional.

Diferentemente das abordagens tradicionais de inferência em nuvem, o sistema proposto mantém as operações matemáticas, as ativações intermediárias e o estado de inferência no dispositivo do usuário, utilizando a infraestrutura remota exclusivamente como fonte de parâmetros.

A arquitetura incorpora mecanismos de paginação semântica, cache hierárquico, carregamento seletivo de especialistas, prefetching preditivo e gerenciamento adaptativo de memória. Uma formulação matemática é apresentada para caracterizar os limites de viabilidade, largura de banda, latência e capacidade computacional.

Argumenta-se que a capacidade máxima de um modelo executável pode ser parcialmente dissociada da capacidade de armazenamento físico do dispositivo, mediante a transferência do problema de residência dos parâmetros para um problema de disponibilidade temporal dos pesos.

**Palavras-chave:** inferência local, virtualização de parâmetros, streaming de pesos, Mixture of Experts, memória hierárquica, inteligência artificial, computação esparsa.

## **1. Introdução**

O paradigma convencional de execução de redes neurais pressupõe que os parâmetros necessários à inferência estejam disponíveis em alguma forma de armazenamento local.

Seja um modelo neural definido por:

\\[ y=f(x;\Theta) \\]

Onde:

- \\(x\\) representa a entrada do modelo;
- \\(\Theta\\) representa o conjunto de parâmetros aprendidos;
- \\(f\\) representa o grafo computacional;
- \\(y\\) representa a saída produzida.

Tradicionalmente, a execução de \\(f\\) exige que \\(\Theta\\) esteja armazenado em memória volátil ou em armazenamento persistente local.

Entretanto, essa exigência deriva principalmente das características dos sistemas computacionais existentes, e não de uma propriedade matemática intrínseca das redes neurais.

Para uma operação individual:

\\[ h\_{l+1}=f_l(h_l;\Theta_l) \\]

Apenas os parâmetros \\(\Theta_l\\), necessários à operação corrente, precisam estar acessíveis durante sua execução.

Portanto, a residência simultânea de todos os parâmetros de um modelo não constitui uma condição matemática necessária para sua inferência.

A hipótese central deste trabalho é:

> A execução de uma rede neural pode ser dissociada da localização física de seus parâmetros, desde que cada subconjunto necessário esteja disponível no momento de sua utilização.

Essa hipótese permite considerar a internet como uma extensão lógica da hierarquia de memória de um sistema de inferência.

## **2. Fundamentação teórica**

### **2.1. Separação entre parâmetros e computação**

Um modelo neural pode ser representado como a composição de operações parametrizadas:

\\[ F(x;\Theta)=f_L\circ f\_{L-1}\circ\cdots\circ f_1(x) \\]

Sendo:

\\[ \Theta=\bigcup\_{l=1}^{L}\Theta_l \\]

Durante a inferência, cada operação consome um subconjunto de parâmetros e produz ativações intermediárias.

Uma vez concluída determinada operação, seus parâmetros podem, em princípio, ser removidos da memória computacional, desde que nenhuma operação pendente dependa deles.

As ativações resultantes, por outro lado, devem ser preservadas conforme as dependências do grafo computacional.

Essa distinção permite separar três componentes fundamentais:

| Componente           | Responsabilidade                        |
| -------------------- | --------------------------------------- |
| Parâmetros           | Armazenamento do conhecimento aprendido |
| Grafo computacional  | Definição das operações matemáticas     |
| Estado de inferência | Representação dinâmica do processamento |

A proposta consiste em desacoplar fisicamente o primeiro componente dos demais.

### **2.2. Analogia com memória virtual**

Sistemas operacionais modernos utilizam memória virtual para permitir que aplicações manipulem espaços de endereçamento que não correspondem diretamente à memória física disponível.

A arquitetura proposta aplica um princípio semelhante aos parâmetros neurais.

| Memória virtual tradicional     | Remote Weight Paging                  |
| ------------------------------- | ------------------------------------- |
| Espaço de endereçamento virtual | Espaço virtual de parâmetros          |
| Página de memória               | Bloco de pesos ou especialista        |
| Tabela de páginas               | Registro de localização de tensores   |
| Page fault                      | Weight fault                          |
| Memória física                  | RAM e VRAM                            |
| Swap                            | Armazenamento local secundário        |
| Paginação remota                | Streaming de parâmetros pela internet |

Entretanto, diferentemente de sistemas tradicionais, a paginação neural pode explorar informações estruturais do modelo, incluindo dependências entre camadas e padrões de ativação de especialistas.

Essa propriedade permite formular estratégias de gerenciamento de memória específicas para redes neurais.

## **3. Arquitetura proposta**

O Remote Weight Paging é constituído por dois domínios independentes: o domínio de armazenamento remoto e o domínio de execução local.

Figura 1 — Arquitetura lógica do Remote Weight Paging. O domínio remoto fornece parâmetros, mas não participa da execução neural.

### **3.1. Repositório remoto de parâmetros**

O servidor remoto é responsável exclusivamente pelo armazenamento e fornecimento dos parâmetros do modelo.

Cada tensor pode ser identificado por uma estrutura lógica:

\\[ I=(m,v,l,e,t,q) \\]

Onde \\(m\\) identifica o modelo, \\(v\\) sua versão, \\(l\\) a camada, \\(e\\) o especialista, \\(t\\) o tensor e \\(q\\) sua representação numérica.

Cada identificador corresponde a uma sequência de bytes imutável.

A infraestrutura remota pode ser implementada utilizando servidores HTTP, armazenamento de objetos, redes de distribuição de conteúdo (CDNs) ou sistemas descentralizados de distribuição de arquivos.

Não é necessária a presença de aceleradores neurais no servidor.

### **3.2. Espaço virtual de parâmetros**

Define-se um espaço virtual:

\\[ \mathcal{V}\_{\Theta}=\\{p_1,p_2,\ldots,p_N\\} \\]

Onde cada \\(p_i\\) representa uma página de parâmetros.

Uma função de localização associa cada página à sua disponibilidade dentro da hierarquia:

\\[ \phi(p_i)\subseteq \\{\text{VRAM,RAM,SSD,REMOTE}\\} \\]

Uma página pode existir simultaneamente em múltiplos níveis de armazenamento.

O motor de inferência seleciona a cópia acessível com menor custo esperado de transferência.

O tamanho de \\(\mathcal{V}\_{\Theta}\\) não precisa corresponder à capacidade física da memória local.

### **3.3. Paginação semanticamente estruturada**

Em sistemas operacionais convencionais, páginas de memória geralmente são organizadas em blocos de tamanho fixo.

No RWP, propõe-se que as unidades de paginação sejam definidas pela estrutura computacional da rede neural.

Uma página pode corresponder a uma matriz, um tensor multidimensional, um especialista MoE completo, uma camada ou uma subdivisão de tensor compatível com os kernels computacionais disponíveis.

Essa abordagem é denominada **Semantic Weight Paging (SWP)**.

O objetivo consiste em minimizar a transferência de bytes que não participarão das operações matemáticas subsequentes.

## **4. Aplicação a arquiteturas esparsas**

### **4.1. Mixture of Experts**

Considere uma camada MoE composta por \\(E\\) especialistas:

\\[ \mathcal{E}=\\{E_1,E_2,\ldots,E_E\\} \\]

Cada especialista é definido por:

\\[ E_i(x)=f_i(x;\Theta_i) \\]

O roteador calcula uma distribuição de pontuações:

\\[ r(x)=W_rx \\]

Em uma estratégia de roteamento Top-K, seleciona-se:

\\[ S(x)=\operatorname{TopK}(r(x),k) \\]

A saída da camada é dada por:

\\[ y=\sum\_{i\in S(x)}g_i(x)E_i(x) \\]

Consequentemente, apenas os parâmetros pertencentes aos especialistas selecionados precisam estar disponíveis para a execução da operação.

A infraestrutura remota não precisa transmitir os parâmetros dos especialistas inativos.

Figura 2 — O roteamento determina quais subconjuntos de parâmetros remotos devem ser transferidos. Os especialistas inativos não são requisitados.

### **4.2. Dissociação entre escala total e escala ativa**

Para uma arquitetura simplificada, com \\(L\\) camadas MoE homogêneas, \\(E\\) especialistas por camada e \\(P_e\\) parâmetros por especialista:

\\[ P\_{\text{total}}=P_s+LEP_e \\]

Onde \\(P_s\\) corresponde aos parâmetros não roteáveis, considerados compartilhados entre as trajetórias de execução.

A quantidade de parâmetros ativos por token é aproximadamente:

\\[ P\_{\text{ativo}}=P_s+LkP_e \\]

A fração ativa corresponde a:

\\[ \rho= \frac{P_s+LkP_e} {P_s+LEP_e} \\]

Quando a contribuição dos especialistas domina a quantidade total de parâmetros:

\\[ \rho\approx\frac{k}{E} \\]

Portanto, mantendo \\(k\\) constante e aumentando \\(E\\), a quantidade total de parâmetros pode crescer sem crescimento proporcional da quantidade de pesos utilizados por token.

Essa propriedade constitui a principal motivação para a aplicação do Remote Weight Paging em arquiteturas MoE.

Entretanto, o roteador, os metadados e a diversidade de especialistas acessados também podem crescer com o modelo, impedindo que essa relação seja interpretada como escalabilidade ilimitada.

## **5. Hierarquia de memória neural**

Propõe-se uma hierarquia composta por cinco níveis de armazenamento.

Figura 3 — Hierarquia de memória proposta. Os níveis superiores fornecem menor latência, enquanto os inferiores ampliam a capacidade de armazenamento.

Cada nível possui diferentes características de capacidade, largura de banda e latência.

Define-se o custo de recuperação de uma página \\(p_i\\) a partir de um nível \\(j\\):

\\[ C_j(p_i)=\tau_j+\frac{s_i}{B_j} \\]

Onde:

\\[ \tau_j=\text{latência de acesso} \\]

\\[ s_i=\text{tamanho da página} \\]

\\[ B_j=\text{largura de banda efetiva} \\]

O gerenciador de memória busca minimizar o custo total das movimentações de parâmetros, respeitando as restrições de capacidade de cada nível.

Na prática, a função de custo também deve incorporar contenção, transferências intermediárias e overhead de descompressão.

## **6. Mecanismo de Weight Fault**

Define-se um *Weight Fault* como a ocorrência de uma operação computacional cujos parâmetros necessários não estão disponíveis no nível de memória exigido para sua execução.

Formalmente:

\\[ \operatorname{WF}(p_i,t)= \begin{cases} 1,&p_i\notin M\_{\text{exec}}(t)\\\ 0,&p_i\in M\_{\text{exec}}(t) \end{cases} \\]

Onde \\(M\_{\text{exec}}(t)\\) representa os parâmetros disponíveis na memória de execução no instante \\(t\\).

Quando um Weight Fault ocorre, o motor resolve a localização dos parâmetros e realiza sua transferência.

Figura 4 — Fluxo simplificado de resolução de um Weight Fault. O acesso pode ser atendido por qualquer nível da hierarquia de memória.

O algoritmo fundamental pode ser representado pelo seguinte pseudocódigo:

```
def resolve_weight(page_id):    if page_id in execution_memory:        return execution_memory[page_id]    for storage in [ram, ssd, remote_storage]:        if storage.contains(page_id):            weight = storage.fetch(page_id)            verify_integrity(weight)            execution_memory.make_space(                weight.size            )            return execution_memory.insert(                page_id, weight            )    raise WeightUnavailableError
```

A implementação real deve incluir operações assíncronas, controle de concorrência, gerenciamento de dependências e mecanismos de recuperação de falhas.

## **7. Formulação do requisito mínimo de memória**

A quantidade mínima de memória necessária à execução não corresponde necessariamente ao tamanho total do modelo.

Define-se:

\\[ M\_{\min}= \max_t \left[ W\_{\text{live}}(t)+ A\_{\text{live}}(t)+ K(t)+ R(t) \right] \\]

Onde:

- \\(W\_{\text{live}}(t)\\) representa os pesos necessários simultaneamente;
- \\(A\_{\text{live}}(t)\\) representa as ativações intermediárias;
- \\(K(t)\\) representa o estado persistente de atenção, como o KV cache;
- \\(R(t)\\) representa buffers e demais requisitos do ambiente de execução.

A condição convencional de residência integral:

\\[ M\_{\text{local}}\geq|\Theta| \\]

É substituída, no sistema proposto, pela condição:

\\[ M\_{\text{local}}\geq M\_{\min} \\]

Associada à disponibilidade externa dos parâmetros.

Se uma operação puder ser subdividida em blocos computacionais menores, o requisito \\(W\_{\text{live}}(t)\\) também poderá ser reduzido mediante *tiling*.

O efeito fundamental dessa arquitetura consiste em transformar uma restrição de capacidade em uma combinação de restrições de capacidade, transferência e tempo.

## **8. Modelo teórico de desempenho**

### **8.1. Volume de dados transferidos**

Considere o conjunto \\(\mathcal{A}\_t\\) de páginas necessárias à geração do token \\(t\\).

Seja \\(\mathcal{C}\_t\\) o conjunto de páginas disponíveis em armazenamento local antes de sua utilização.

O volume de dados recuperados remotamente é dado por:

\\[ D_t= \sum\_{p_i\in\mathcal{A}\_t\setminus\mathcal{C}\_t} s_i \\]

Assumindo uma política de cache que evite recuperações remotas redundantes da mesma página durante o token.

Para uma arquitetura homogênea de especialistas, com \\(b\\) bits por parâmetro e taxa de acerto \\(H\\):

\\[ \mathbb{E}[D_t]\approx (1-H)LkP_e\frac{b}{8} \\]

Essa expressão pressupõe que os parâmetros compartilhados estejam disponíveis localmente e desconsidera metadados de quantização.

### **8.2. Limite imposto pela largura de banda**

Se \\(B\\) representa a largura de banda efetiva da rede em bytes por segundo, o tempo mínimo associado à transferência de \\(D_t\\) bytes é:

\\[ T\_{\text{transfer}}\geq\frac{D_t}{B} \\]

Para uma sequência suficientemente longa, a taxa sustentável de geração limitada pela rede satisfaz:

\\[ R\_{\text{tokens}}\leq \frac{B}{\mathbb{E}[D_t]} \\]

Logo:

\\[ R\_{\text{tokens}}\lesssim \frac{8B} {(1-H)LkP_eb} \\]

Essa relação evidencia a importância de quatro fatores:

- Esparsidade da arquitetura neural;
- Taxa de acerto do cache local;
- Representação numérica dos parâmetros;
- Largura de banda disponível.

### **8.3. Limite imposto pela latência**

O volume transferido não constitui a única limitação.

Como o roteamento dos especialistas pode depender das ativações produzidas pelas camadas anteriores, determinadas solicitações remotas apresentam dependências causais.

Seja \\(n\_{\text{crit}}\\) o número de rodadas de comunicação sequenciais e inevitáveis no caminho crítico de uma operação.

Para uma latência média de ida e volta \\(\tau\\):

\\[ T\_{\text{latência}}\gtrsim n\_{\text{crit}}\tau \\]

Mesmo que a largura de banda seja arbitrariamente elevada, a dependência sequencial entre operações pode impor um limite significativo ao desempenho.

De maneira geral, considerando sobreposição ideal entre computação e transferência, em regime sustentável:

\\[ T\_{\text{token}}\gtrsim \max\left( T\_{\text{compute}}, \frac{\mathbb{E}[D_t]}{B}, n\_{\text{crit}}\tau \right) \\]

O tempo observado será determinado pelo caminho crítico real do grafo de execução.

## **9. Estratégias de otimização**

### **9.1. Cache adaptativo de especialistas**

O sistema pode utilizar o histórico de roteamento para estimar a probabilidade de reutilização de cada especialista.

Seja:

\\[ q_i(t)= \Pr(p_i\text{ ser requisitada em uma janela futura}) \\]

Uma função heurística de prioridade pode ser definida como:

\\[ V_i(t)= \frac{q_i(t)\cdot\Delta C_i}{s_i} \\]

Onde \\(\Delta C_i\\) representa o custo de transferência evitado ao preservar determinada página em cache.

Páginas com maior valor esperado por unidade de memória recebem prioridade de residência local.

A política pode ser adaptada dinamicamente ao contexto processado, à frequência de ativação e à disponibilidade de memória.

### **9.2. Prefetching preditivo**

Uma limitação fundamental dos modelos MoE consiste na natureza dinâmica do roteamento.

Propõe-se a utilização de um preditor auxiliar:

\\[ \hat{S}\_{l+1}=P(h_l,\mathcal{H}) \\]

Onde \\(\mathcal{H}\\) representa o histórico de ativações e roteamentos.

O preditor estima quais especialistas poderão ser selecionados nas próximas operações, permitindo iniciar suas transferências antes da resolução definitiva do roteador.

Figura 5 — Representação conceitual da sobreposição entre transferência e computação. Não representa um resultado experimental.

Predições incorretas podem causar transferências desnecessárias. Portanto, o prefetching deve ser condicionado à probabilidade de acerto e ao benefício esperado.

Para preservar a equivalência matemática do modelo, o preditor não deve substituir a decisão definitiva do roteador.

### **9.3. Quantização orientada ao transporte**

A quantização reduz o volume de parâmetros transferidos entre os níveis de armazenamento.

Para um tensor com \\(P\\) parâmetros:

\\[ s(P,b)\approx\frac{Pb}{8} \\]

Representações compactas podem ser mantidas durante o transporte e processadas diretamente por kernels quantizados ou descomprimidas no dispositivo local.

A quantização atua, portanto, simultaneamente sobre o consumo de memória e a demanda de largura de banda.

Entretanto, mudanças de precisão alteram potencialmente a função neural executada e devem ser consideradas separadamente das otimizações transparentes de transporte.

### **9.4. Amortização temporal**

Múltiplos tokens ou sequências podem utilizar os mesmos especialistas.

Quando operações independentes compartilham parâmetros, sua execução agrupada permite amortizar o custo de recuperação dos pesos.

Se um especialista recuperado remotamente for utilizado em \\(n\\) operações antes de sua remoção:

\\[ D\_{\text{amortizado}}=\frac{s_i}{n} \\]

O processamento em lotes, o preenchimento de contexto e determinadas estratégias de decodificação especulativa podem explorar essa propriedade, respeitando as dependências autorregressivas.

## **10. Equivalência matemática e integridade**

Uma propriedade desejável do Remote Weight Paging é a transparência semântica.

Seja:

\\[ F\_{\text{resident}}(x;\Theta) \\]

A execução convencional de um modelo residente localmente, e:

\\[ F\_{\text{remote}}(x;\Theta) \\]

A execução através de parâmetros recuperados remotamente.

Sob as condições de identidade dos parâmetros, preservação do grafo computacional e equivalência das operações numéricas:

\\[ F\_{\text{remote}}(x;\Theta) = F\_{\text{resident}}(x;\Theta) \\]

A localização física dos pesos não deve alterar o comportamento matemático do modelo.

Para garantir essa propriedade, cada página pode ser associada a um hash criptográfico:

\\[ H_i=\operatorname{Hash}(p_i) \\]

O motor verifica a integridade e a versão dos parâmetros recebidos antes de utilizá-los.

Diferenças de precisão, kernels computacionais ou ordem de operações podem impedir equivalência bit a bit, mesmo quando a arquitetura neural permanece funcionalmente equivalente.

## **11. Privacidade e segurança**

Diferentemente da inferência convencional em nuvem, a arquitetura proposta não exige o envio explícito do prompt do usuário ou de suas ativações intermediárias.

Figura 6 — Separação entre dados privados de inferência e infraestrutura de distribuição de parâmetros.

Entretanto, a arquitetura não garante privacidade absoluta.

Como a seleção de especialistas depende da entrada, os padrões de requisições remotas podem revelar informações indiretas sobre o contexto processado.

Esse fenômeno constitui um potencial canal lateral de informação.

Possíveis mecanismos de mitigação incluem requisições agrupadas, preenchimento artificial de acessos, proxies, pré-carregamento independente do contexto e protocolos de recuperação privada de informação.

Tais mecanismos introduzem custos adicionais de comunicação e constituem uma dimensão importante do problema de otimização.

## **12. Relação com trabalhos existentes**

A proposta situa-se na interseção entre sistemas de offloading, computação neural esparsa e distribuição de recursos pela internet.

| Trabalho relacionado | Relação com a proposta                                                                 |
| -------------------- | -------------------------------------------------------------------------------------- |
| FlexGen              | Execução de modelos maiores que a memória da GPU utilizando armazenamento hierárquico. |
| LLM in a Flash       | Recuperação seletiva de parâmetros armazenados em memória flash.                       |
| Mixtral of Experts   | Roteamento dinâmico de subconjuntos de especialistas.                                  |
| MoE-Infinity         | Cache e prefetching de especialistas orientados por padrões de ativação.               |
| Petals               | Inferência colaborativa de grandes modelos através da internet.                        |

FlexGen e LLM in a Flash demonstram a relevância da separação entre residência dos parâmetros e capacidade de execução.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://proceedings.mlr.press\&sz=32)

Proceedings of Machine Learning Research+1



MoE-Infinity explora padrões de ativação para otimizar a movimentação de especialistas entre níveis de memória.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv



Petals demonstra uma abordagem de distribuição da própria computação neural entre dispositivos conectados pela internet.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://papers.nips.cc\&sz=32)

NeurIPS Papers



O Remote Weight Paging diferencia-se conceitualmente por combinar a distribuição remota de parâmetros com a preservação da execução neural no dispositivo local.

Sua contribuição proposta não consiste na invenção isolada de mecanismos de cache, paginação ou offloading, mas na integração desses mecanismos em uma abstração de memória neural virtual que incorpora a internet como nível de armazenamento.

A originalidade científica dessa combinação deverá ser estabelecida mediante revisão sistemática mais abrangente da literatura.

## **13. Limitações e questões em aberto**

A arquitetura proposta apresenta limitações que impedem assumir sua viabilidade prática sem avaliação experimental.

**13.1. Largura de banda.** A transferência de grandes volumes de parâmetros pode superar substancialmente a capacidade de conexões domésticas.

**13.2. Latência causal.** A dependência entre camadas pode impedir a paralelização completa das solicitações remotas.

**13.3. Imprevisibilidade do roteamento.** A seleção dinâmica dos especialistas dificulta a antecipação exata dos parâmetros necessários.

**13.4. Saturação do cache.** Modelos com baixa localidade temporal podem exigir recuperação frequente de especialistas anteriormente descartados.

**13.5. Capacidade computacional.** A virtualização dos pesos não reduz automaticamente a quantidade de operações matemáticas exigidas pela inferência.

**13.6. Estado de contexto.** O KV cache e demais ativações podem tornar-se restrições dominantes de memória, independentemente da localização dos pesos.

**13.7. Disponibilidade externa.** Falhas de conectividade ou indisponibilidade do repositório podem interromper a execução.

**13.8. Custo econômico.** O armazenamento remoto pode ser relativamente barato, mas o tráfego recorrente de grandes quantidades de dados pode apresentar custos superiores aos da distribuição integral do modelo.

**13.9. Privacidade indireta.** Padrões de acesso a especialistas podem permitir inferências sobre as entradas do usuário.

Essas limitações não invalidam a possibilidade computacional da arquitetura, mas delimitam as condições necessárias para sua utilização prática.

## **14. Hipóteses para pesquisas futuras**

A proposta estabelece as seguintes hipóteses passíveis de investigação:

| Hipótese | Descrição                                                                                                                                 |
| -------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| H1       | A capacidade total de parâmetros pode exceder substancialmente o armazenamento local sem impedir a execução.                              |
| H2       | A localidade temporal de especialistas pode reduzir significativamente o tráfego remoto.                                                  |
| H3       | A paginação semanticamente estruturada pode reduzir transferências desnecessárias em relação à paginação genérica.                        |
| H4       | O prefetching orientado por ativações pode reduzir a latência perceptível da recuperação de parâmetros.                                   |
| H5       | Arquiteturas MoE com maior razão entre especialistas disponíveis e especialistas ativos podem beneficiar-se mais da virtualização remota. |
| H6       | Modelos podem ser projetados ou treinados especificamente para favorecer a localidade de acesso aos pesos.                                |

A última hipótese sugere uma possível mudança de paradigma: arquiteturas neurais futuras poderiam ser otimizadas não apenas para qualidade de resposta e eficiência computacional, mas também para eficiência de movimentação dos próprios parâmetros.

## **15. Conclusão**

Este trabalho apresentou o Remote Weight Paging, uma arquitetura teórica para a execução local de redes neurais cujos parâmetros são parcial ou integralmente hospedados em infraestrutura remota.

A proposta fundamenta-se na observação de que parâmetros neurais constituem dados utilizados por operações matemáticas, e que sua residência simultânea em memória física não é uma exigência intrínseca à inferência.

Mediante a virtualização do espaço de parâmetros, a paginação semanticamente estruturada e o carregamento seletivo de especialistas, torna-se possível conceber sistemas nos quais a escala total de um modelo excede substancialmente os recursos de armazenamento do dispositivo executor.

A arquitetura não elimina os custos associados à escala neural. Em vez disso, redistribui esses custos entre computação local, armazenamento hierárquico, comunicação e gerenciamento temporal de parâmetros.

Sua viabilidade prática depende, principalmente, da esparsidade do modelo, da previsibilidade dos acessos, da eficiência do cache e das características da infraestrutura de comunicação.

Conclui-se que o tamanho de um modelo neural não precisa constituir um limite rígido de executabilidade local. Sob condições adequadas, pode constituir predominantemente uma variável de desempenho e disponibilidade.

A internet, nesse paradigma, deixa de atuar exclusivamente como meio de acesso a serviços de inteligência artificial e passa a integrar o próprio espaço virtual de memória da máquina que executa a inteligência artificial.

## **Referências**

[1] Sheng, Y. et al. (2023). *FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU*. Proceedings of the 40th International Conference on Machine Learning. [Publicação](https://proceedings.mlr.press/v202/sheng23a.html?utm_source=chatgpt.com).

[2] Alizadeh, K. et al. (2024). *LLM in a Flash: Efficient Large Language Model Inference with Limited Memory*. Association for Computational Linguistics. [Publicação](https://aclanthology.org/2024.acl-long.678/?utm_source=chatgpt.com).

[3] Jiang, A. Q. et al. (2024). *Mixtral of Experts*. arXiv:2401.04088. [Publicação](https://arxiv.org/abs/2401.04088?utm_source=chatgpt.com).

[4] *MoE-Infinity: Offloading-Efficient MoE Model Serving*. arXiv:2401.14361. [Publicação](https://arxiv.org/abs/2401.14361?utm_source=chatgpt.com).

[5] Borzunov, A. et al. (2023). *Distributed Inference and Fine-tuning of Large Language Models Over the Internet*. Advances in Neural Information Processing Systems. [Publicação](https://papers.nips.cc/paper/2023/hash/28bf1419b9a1f908c15f6195f58cb865-Abstract-Conference.html?utm_source=chatgpt.com).

**
