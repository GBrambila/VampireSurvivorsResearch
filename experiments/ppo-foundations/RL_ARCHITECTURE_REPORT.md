# Preparação de arquiteturas neurais para o PPO de 315 s

A MLP 64×64 reproduziu exatamente as probabilidades das nove ações e os valores do crítico dos dois checkpoints históricos. A troca entre inimigos comuns quase equidistantes mudou 1,24% dos argmax no melhor checkpoint e 1,13% no final. A permutação arbitrária dos mesmos conjuntos mudou 5,27% e 5,37%, respectivamente. O crítico concentrou gradientes nos primeiros slots de comuns. O JSON contém os agregados por checkpoint, por origem da observação e por teste. [Resultados](../../RL_ARCHITECTURE_DIAGNOSTICS.json) · [Script de diagnóstico](../../scripts/diagnose_ppo.py)

## Amostra

Usei o cenário resolvido de `config/forest_rl_315s.json` e o experimento dos manifestos do run `runs/rl-315s-xp1000-lr0001`. A recompensa registrada é `0,10 × segundos ativos + 10,0 × XP bruto − 2,0 em caso de morte`. O horizonte é 315 s, o passo de física é 1/60 s e cada decisão dura até quatro ticks. Os dois modelos, `step-06085120` e `step-06999040`, foram avaliados sobre os mesmos vetores `float32`.

| Origem dos estados | Episódios | Observações | Tempo das amostras |
| --- | ---: | ---: | --- |
| PPO determinístico, cinco episódios por checkpoint | 10 | 640 | 0,27–74,28 s |
| Referências fixas leste e oeste, cinco episódios por direção | 10 | 320 | 1,87–260,77 s |
| PPO com preferência por passivos nas ofertas legais | 5 | 64 | 9,33–56,75 s, após equipar um passivo |
| Total | 25 | 1.024 | 0,27–260,77 s |

As trajetórias usam as seeds de desenvolvimento 2001–2005. O grupo de passivos alterna os checkpoints por seed e a preferência entre AmountCharm e ArmorCharm pela paridade da seed. Ele cobre 26 observações com AmountCharm e 45 com ArmorCharm, incluindo sete com ambos. Os outros dois grupos usaram a preferência por Whip do manifesto. As 960 observações dessas trajetórias tinham ambos os passivos ausentes. O diagnóstico usa as trajetórias fixas para ampliar a cobertura temporal e as trajetórias com passivos para medir níveis efetivamente equipados. Os agregados exclusivos das trajetórias PPO com as regras do manifesto estão em `ppo` no JSON.

A coleta selecionou um estado pré-ação a partir dos candidatos a cada quatro decisões, escolhendo o candidato mais próximo do ponto médio de cada estrato de tempo ativo do episódio. As oito janelas de tempo `[0,20)`, `[20,40)`, `[40,60)`, `[60,120)`, `[120,180)`, `[180,240)`, `[240,300)` e `[300,315]` receberam 344, 314, 147, 143, 60, 13, 3 e 0 amostras. A captura levou 58,45 s de parede. O SHA-256 dos 1.024 vetores é `0f7efa4ede46b6e41967c4d19a60c79079b59ba1b85783a9732b957ea855ac8d`.

## Sensibilidade à ordenação

Cada teste moveu linhas completas com os valores, as máscaras de validade e a presença. O vetor de cada outro grupo foi mantido idêntico. A troca dos dois mais próximos usa sempre os dois primeiros comuns publicados. A troca quase equidistante usa o primeiro par adjacente cuja diferença absoluta de distância é de até 0,05 u. A permutação arbitrária sorteia uma permutação diferente da identidade entre as linhas presentes, com seed `619031`. Posições preenchidas por padding ficam no lugar. A simulação permanece no estado registrado durante todos os testes.

Cada célula de métrica mostra **média / mediana / P95**. A mudança de argmax é codificada por observação como 0% ou 100%. A distância de variação total é `½ Σ|p−q|` e a KL é `KL(p_original ∥ p_perturbada)` em nats. O ângulo é a menor separação, em graus, quando as duas ações têm movimento.

| Checkpoint | Teste | Elegíveis | Mudança de argmax (%) | Variação total | KL | \|ΔV\| | Ângulo (°) |
| --- | --- | ---: | --- | --- | --- | --- | --- |
| Melhor | Dois comuns mais próximos | 1.024 | 0,78 / 0 / 0 | 0,00389 / 0,00093 / 0,01878 | 0,000199 / 0,00000264 / 0,00114 | 0,589 / 0,156 / 2,541 | 0,40 / 0 / 0 |
| Final | Dois comuns mais próximos | 1.024 | 0,88 / 0 / 0 | 0,00554 / 0,00157 / 0,02567 | 0,000371 / 0,00000763 / 0,00174 | 0,668 / 0,174 / 2,914 | 0,40 / 0 / 0 |
| Melhor | Comuns adjacentes, até 0,05 u | 970 | 1,24 / 0 / 0 | 0,00574 / 0,00098 / 0,02852 | 0,000641 / 0,00000316 / 0,00234 | 0,138 / 0,052 / 0,480 | 0,56 / 0 / 0 |
| Final | Comuns adjacentes, até 0,05 u | 970 | 1,13 / 0 / 0 | 0,00633 / 0,00157 / 0,03214 | 0,000561 / 0,00000865 / 0,00259 | 0,202 / 0,066 / 0,811 | 0,65 / 0 / 0 |
| Melhor | Comuns, permutação arbitrária | 1.024 | 5,27 / 0 / 100 | 0,02855 / 0,00692 / 0,13697 | 0,01085 / 0,000145 / 0,05638 | 3,415 / 1,217 / 13,590 | 3,08 / 0 / 45 |
| Final | Comuns, permutação arbitrária | 1.024 | 5,37 / 0 / 100 | 0,03201 / 0,00949 / 0,14568 | 0,01180 / 0,000319 / 0,05743 | 3,864 / 1,590 / 15,156 | 3,56 / 0 / 45 |
| Melhor | Gemas, permutação arbitrária | 611 | 0,49 / 0 / 0 | 0,00457 / 0,00044 / 0,02413 | 0,000536 / 0,00000074 / 0,00173 | 0,299 / 0,143 / 1,140 | 0,22 / 0 / 0 |
| Final | Gemas, permutação arbitrária | 611 | 1,64 / 0 / 0 | 0,00484 / 0,00090 / 0,02242 | 0,000413 / 0,00000303 / 0,00131 | 0,286 / 0,132 / 1,020 | 1,03 / 0 / 0 |
| Ambos | Prioritários, permutação arbitrária | 0 | — | — | — | — | — |

Todos os argmax elegíveis, originais e perturbados, corresponderam a movimento. O JSON registra zero casos de movimento → IDLE, IDLE → movimento e IDLE → IDLE. As 31 observações com prioritários tinham uma única entidade desse grupo. A permutação de duas ou mais permanece sem estimativa. Para o par quase equidistante, a diferença de distância foi de 0,0245 u em média, 0,0234 u na mediana e 0,0478 u no P95. O primeiro membro ocupou a posição 4 na mediana e o par coincidiu com os dois primeiros em 147 casos.

Somente nas trajetórias PPO com o perfil do manifesto, as trocas quase equidistantes mudaram 1,49% e 1,16% das ações, com `|ΔV|` médio de 0,127 e 0,197. A permutação arbitrária dos comuns mudou 4,84% e 4,06% das ações, com `|ΔV|` médio de 4,40 e 4,73. A permutação arbitrária explora uma entrada fora da ordenação de treino, enquanto o par quase equidistante representa uma inversão que pode acontecer com pequena mudança de distância. Posicionamentos angulares muito diferentes continuam possíveis em um par próximo em distância.

## Sensibilidade aos grupos e campos

No ator, calculei por escalar a raiz de `Σ_a π(a|x) (∂ log π(a|x) / ∂x_j)²`. No crítico, usei `|∂V/∂x_j|`. Cada diagnóstico resume a raiz da média dos quadrados (RMS) sobre os escalares válidos do grupo, por observação. As derivadas são em relação à entrada normalizada. Incluem valores discretos formalmente diferenciáveis no vetor e zeros com validade 1. Máscaras ficaram fixas. Para os testes finitos, dividi a variação total e `|ΔV|` pela norma L2 da mudança normalizada efetiva em cada observação. O JSON contém também magnitudes absolutas, contagens de escalares, medianas e P95.

| Grupo | N gradiente / edição | RMS ator, melhor / final | RMS crítico, melhor / final | TV / L2, melhor / final | \|ΔV\| / L2, melhor / final |
| --- | ---: | --- | --- | --- | --- |
| Comuns | 1.024 / 1.024 | 0,0125 / 0,0137 | 1,21 / 1,31 | 0,00457 / 0,00571 | 1,86 / 1,86 |
| Prioritários | 31 / 31 | 0,00452 / 0,00854 | 0,837 / 1,06 | 0,00148 / 0,00353 | 1,40 / 1,65 |
| Regiões | 1.024 / 1.024 | 0,0141 / 0,0152 | 1,70 / 1,88 | 0,00423 / 0,00472 | 0,465 / 0,444 |
| Gemas | 716 / 716 | 0,0229 / 0,0265 | 0,908 / 0,925 | 0,00363 / 0,00443 | 0,338 / 0,347 |
| Global | 1.024 / 1.024 | 0,0159 / 0,0174 | 7,42 / 7,86 | 0,0171 / 0,0175 | 45,4 / 46,3 |
| Arma e geometria | 1.024 / 1.024 | 0,0188 / 0,0208 | 4,49 / 4,85 | 0,00925 / 0,0105 | 8,88 / 9,55 |
| Passivos | 1.024 / 64 | 0,00531 / 0,00590 | 0,271 / 0,299 | 0,00275 / 0,00378 | 0,0605 / 0,0719 |

Os valores da tabela são médias. Nos testes finitos, o sinal das edições bidirecionais alternou por índice de observação.

- **Inimigos comuns e prioritários.** Rotação de ±5° em `x,y`, escala de ±10% em `vx,vy`, escala de ±10% no raio e nas dimensões do corpo circular, e redução de 10% no HP. Cada teste usa a primeira linha elegível do grupo. O teste conjunto combina essas quatro edições. O teste isolado de distância desloca `x,y` radialmente em ±5%, atualiza `distance_u`, respeita a ordem por distância e mantém a entidade na mesma região e no mesmo estado de visibilidade pela câmera. O teste por rotação mantém a distância, a região e o estado de câmera.
- **Gemas.** Rotação de ±5° na primeira gema elegível da lista de vizinhas que permanece na região, e soma de 1 XP bruto ao valor da primeira elegível. A regra do pin extra de maior valor restringe edições quando ele está presente. A amostra teve até 24 gemas publicadas por observação. O teste conjunto aplica as duas edições.
- **Regiões.** Escala de ±10% nos quatro momentos válidos de `speed_u_s` em cada região publicada. Contagens e número de amostras ficam constantes. **Estado global.** Redução de 10% no HP atual e atualização de `hp_fraction` para conservar a relação com `hp_max`.
- **Arma e geometria.** Variação de 50 ms no tempo restante do Whip com direção alternada, revertida quando necessário para ficar entre zero e o ciclo efetivo. O teste de área aplica ±10% na área configurada e nas dimensões dos retângulos presentes. O teste conjunto aplica as duas mudanças.
- **Passivos.** Mudança de um nível no primeiro passivo equipado e elegível, limitada à faixa configurada por item. Presença e validade continuam com os valores originais.

| Campo | N de edições | RMS ator, melhor / final | RMS crítico, melhor / final | TV / L2, melhor / final | \|ΔV\| / L2, melhor / final |
| --- | ---: | --- | --- | --- | --- |
| Posição dos comuns | 1.024 | 0,0273 / 0,0295 | 1,28 / 1,35 | 0,00865 / 0,0101 | 2,22 / 2,21 |
| Distância dos comuns | 1.024 | 0,0120 / 0,0125 | 4,00 / 4,40 | 0,0107 / 0,0113 | 8,86 / 9,58 |
| Velocidade dos comuns | 1.024 | 0,0236 / 0,0261 | 2,58 / 2,82 | 0,00808 / 0,0113 | 3,89 / 4,02 |
| Raio dos comuns | 1.024 | 0,00708 / 0,00785 | 0,215 / 0,233 | 0,00223 / 0,00239 | 0,532 / 0,444 |
| HP dos comuns | 1.024 | 0,00674 / 0,00767 | 0,225 / 0,259 | 0,00114 / 0,00171 | 0,178 / 0,202 |
| Posição das gemas | 707 | 0,0269 / 0,0311 | 0,998 / 1,01 | 0,0132 / 0,0155 | 1,03 / 1,24 |
| XP bruto das gemas | 716 | 0,0103 / 0,0123 | 0,661 / 0,679 | 0,00353 / 0,00408 | 0,330 / 0,322 |
| Cooldown restante do Whip | 1.021 | 0,0597 / 0,0642 | 1,17 / 1,48 | 0,0241 / 0,0264 | 1,17 / 1,48 |
| Área do Whip e seus retângulos | 1.024 | — | — | 0,00452 / 0,00519 | 9,05 / 9,68 |
| Nível do passivo equipado | 64 | 0,00657 / 0,00910 | 0,0683 / 0,0809 | 0,00275 / 0,00378 | 0,0605 / 0,0719 |

O relógio do Whip teve o maior RMS do ator entre os campos destacados. A edição de 50 ms deslocou pouco a distribuição em valor absoluto, com TV média de 0,00045 e 0,00050 e P95 de 0,00219 e 0,00233. Para o crítico, a edição coerente de HP global obteve `|ΔV|` médio de 2,10 e 2,37, e a de área do Whip 0,51 e 0,55. A distância dos comuns gerou mais resposta no crítico que o raio ou HP nos testes locais. Nas gemas, a sensibilidade normalizada à posição foi maior que a sensibilidade ao valor, enquanto o passo de 1 XP bruto gerou mais TV absoluta que a rotação. Cada comparação depende da escala, da direção da edição e dos estados elegíveis.

O gradiente RMS do crítico nos dois primeiros slots comuns foi 2,52 e 2,71, frente a 0,85 e 0,95 nos demais. No ator, os valores foram 0,0125 e 0,0143 nos dois primeiros, frente a 0,0125 e 0,0136 nos demais. A posição no vetor parece carregar um sinal de proximidade para o crítico. Vale oferecer uma medida de proximidade explicitamente no ramo de conjuntos. A baixa resposta ao tamanho do corpo e ao HP dos comuns também pode refletir a pouca variação desses campos nas primeiras ondas. Os dados de prioritários e passivos cobrem poucas trajetórias e tipos de estado.

As sondas mantiveram as máscaras, os grupos alheios e as relações locais descritas. Momentos regionais, atributos consolidados e campos redundantes de outros grupos conservaram seus valores originais. Uma mudança individual pode ficar incompatível com o resumo regional, com atributos do tipo ou com os bônus globais do passivo. Os gradientes marginais também diferenciam campos correlacionados separadamente. Essas medidas caracterizam respostas locais da rede. A relação com desempenho, mecânicas aprendidas e causalidade exigiria ablação ou nova avaliação por episódios.

## Contrato da observação

A Observação v2 decodificada usa a revisão de contrato `069ad104fa5cf391951bfc77d827679ec72ea0aa`. O encoder determinístico usa versão 1, `float32` e vetor achatado. `Encoder.specification()` fornece o offset, número de linhas, número de colunas, nomes e escala de cada campo, identidades dos passivos e bordas do histograma de HP. O JSON registra a especificação completa usada nesta amostra. [Encoder](../../src/vs_sim/research/encoder.py) · [Produtor espacial](../../src/vs_sim/research/spatial_observation.py) · [Casos de equivalência e máscaras](../../tests/test_rl_encoder.py)

| Grupo | Offset com limite 32 | Linhas | Campos de valor por linha | Colunas por linha | Entradas |
| --- | ---: | ---: | ---: | ---: | ---: |
| `global` | 0 | 1 | 63 | 127 | 127 |
| `common` | 127 | 32 | 26 | 53 | 1.696 |
| `priority` | 1.823 | 16 | 26 | 53 | 848 |
| `regions` | 2.671 | 32 | 45 | 91 | 2.912 |
| `gems` | 5.583 | 25 | 3 | 7 | 175 |
| `weapons` | 5.758 | 1 | 10 | 21 | 21 |
| `whip_geometry` | 5.779 | 3 | 4 | 9 | 27 |
| `passives` | 5.806 | 2 | 2 | 5 | 10 |
| **Total** | | | | | **5.816** |

Para uma linha com `F` campos, a ordem é `F` valores, `F` máscaras individuais de validade e uma máscara de presença. A normalização é `x/(abs(x)+escala)`, ou recorte em `[-1,1]` com escala nula. Por exemplo, posição e distância usam 4,65 u, componentes de velocidade 1 u/s, HP de inimigo 5, raio do inimigo 0,1 u, XP bruto da gema 5 e tempo restante do Whip 1,35 s. Flags e tipos codificados em indicadores usam recorte. Um campo indisponível, inválido ou não finito fica com valor 0 e validade 0. Um valor observado de zero, inclusive `False`, fica com valor 0 e validade 1. Coordenadas v2 usam +X à direita e +Y para cima. Os valores de ataque, modificadores e raio magnético brutos conservam as unidades do produtor antes da normalização.

- **Global.** É uma linha sempre presente. `v2_observed` distingue disponibilidade da percepção. A linha inclui fase, HP, nível, XP, vetor e direção do jogador, limites de cobertura, contagens, completude, disponibilidade de recursos e modificadores. Contagens de pins publicados e omitidos podem mudar com o limite. IDs, temporizadores internos de spawn e origem do pacote ficam fora do vetor da política.
- **Inimigos.** Comuns elegíveis ficam no raio de detalhe. Prioritários são chefes e podem estar fora do raio e da câmera. Os produtores ordenam cada lista por distância e estabilizam os empates pelo índice de enumeração. O encoder conserva a ordem recebida e preenche a cauda com zeros quando faltam linhas. Para Deep Sets, a ordem dos membros de cada lista truncada é permutável. A seleção dos membros por distância e prioridade faz parte da observação.
- **Regiões.** Os 32 índices seguem `anel × 8 + setor`, a partir de norte em sentido horário. Os anéis abrangem `[0,R0)`, `[R0,R1)`, `[R1,R_detalhe]` e `(R_detalhe,∞)`. A ordem é semântica. Uma linha ausente tem presença 0. A cobertura completa de inimigos permite zeros válidos para as respectivas contagens e, com câmera conhecida, para a contagem na câmera. A cobertura completa de gemas autoriza zero válido de gemas. Com cobertura incompleta, as contagens ausentes correspondentes podem ser desconhecidas. Distância mínima, bins de HP e momentos sem amostras continuam com validade 0. Quando há região publicada apenas por gemas ou apenas por inimigos, presença 1 sinaliza a região e cada campo mantém sua própria disponibilidade. Multiplicar a linha inteira pela presença apagaria a diferença entre vazio conhecido e desconhecido.
- **Gemas.** Até 24 vizinhas no raio de detalhe, por distância, com estabilidade de empate no simulador. O slot 25 recebe a gema de maior XP conhecido no raio quando ela ficaria fora das 24. Para agregação como conjunto, preservam-se os membros e suas máscaras. Se a arquitetura usar explicitamente a indicação da seleção extra, o último slot tem papel próprio e deve ser extraído antes da agregação das vizinhas.
- **Arma e geometria.** A linha de arma é a do Whip (`type_raw=3`, `HorizontalSlash` no simulador). O cooldown restante pode ter zero válido quando o timer nativo reporta zero. O grupo de geometria contém até três retângulos estimados por ordem dos golpes, com centros e dimensões. Golpes adicionais têm contagem na linha da arma. A posição da arma e a sequência dos retângulos são semânticas.
- **Passivos.** Os slots fixos são AmountCharm (`55`) e ArmorCharm (`57`), nessa ordem. Uma lista completa permite `equipped=0` válido para item ausente, com `present=0` e nível inválido. Uma lista indisponível ou incompleta pode deixar a ausência desconhecida. Manter a identidade dos slots e a validade individual preserva essa distinção.

`common_limit` aceita de 1 a 128. A dimensão é `4.120 + 53 × common_limit`. Verifiquei 4.173, 4.968, 5.816, 7.512 e 10.904 entradas para limites 1, 16, 32, 64 e 128. Os offsets após `common` se deslocam. `ObservationOptions` limita a publicação e o encoder trunca a lista recebida até seu limite. O censo de regiões tem cobertura própria. Um checkpoint e seu `Box` continuam vinculados à especificação exata usada no treino. Um futuro extrator por linha pode reutilizar a mesma estrutura de pesos entre layouts, mas o carregamento entre limites exigirá tratamento explícito e verificação do efeito do truncamento.

## Seleção de arquitetura e compatibilidade

`ppo.architecture` aceita `"mlp"` e assume esse valor quando omitido. A seleção retorna uma classe ou alias SB3 e `policy_kwargs` a partir do experimento e de `Encoder.specification()`. A MLP usa o alias nativo `MlpPolicy`, `hidden_layers` em ambos os ramos, `FlattenExtractor`, `Tanh` e a inicialização ortogonal do SB3. O manifesto de novos checkpoints registra a arquitetura no topo e na configuração do experimento. Manifestos históricos sem os campos resolvem para a MLP. A leitura verifica a consistência do manifesto. A restauração nativa do SB3 usa a classe e os argumentos gravados junto com pesos e otimizador.

| Caminho | Ponto de integração |
| --- | --- |
| Treino novo, etapa de recompensa e bancada | `train._training_model` usa `architecture.policy_options` para construir `TimedPPO`. A etapa de recompensa copia o ator por `architecture.transfer_actor`. |
| Retomada | `train._training_model` usa `checkpoint.load_checkpoint_model` com `TimedPPO`, restaura o Adam, mantém o agendamento do PPO e aplica a taxa vigente ao otimizador. |
| Avaliação de desenvolvimento durante o treino | `DevelopmentTrainingLog` usa `model.predict` no próprio modelo. |
| Avaliação externa, reprodução e acompanhamento | `checkpoint.load_policy` usa o mesmo carregador com PPO. `evaluate`, o viewer direto e `CheckpointFollower` consomem `LoadedPolicy`. As ações determinísticas vêm de `predict` e a amostragem estocástica vem da distribuição com RNG isolado. |
| Latest, best e histórico | `RunJournal` publica as referências e o histórico. `CheckpointFollower` resolve a seleção e usa o carregador comum para trocar modelos. |

| Checkpoint | Observações | Máx. \|Δp\| | Máx. \|ΔV\| | Argmax diferentes | Adam na retomada |
| --- | ---: | ---: | ---: | ---: | --- |
| `step-06085120` | 1.024 | 0 | 0 | 0 | 12 estados de parâmetros, SHA-256 idêntico |
| `step-06999040` | 1.024 | 0 | 0 | 0 | 12 estados de parâmetros, SHA-256 idêntico |

A captura de referência usou o código anterior da revisão `320aa70be03b6f7b4b0f706ee398860843d88304`, antes da alteração da infraestrutura. Comparei inferência e restauração pelo treinador a partir dos mesmos 1.024 vetores em batches de 128. As tolerâncias absolutas eram `1e-7` para probabilidades e `1e-5` para o crítico, com tolerância relativa zero. Na retomada de teste sem aprendizado, os erros máximos também foram zero. Os hashes do Adam incluem tensores e grupos de parâmetros. Os hashes dos dois modelos, dos manifestos e de `monitor.json`, `development.jsonl` e `training.json` do run coincidiram entre captura e diagnóstico.

### Arquivos da entrega

- [architecture.py](../../src/vs_sim/research/architecture.py) seleciona a política e encapsula a transferência do ator da MLP.
- [experiment.py](../../src/vs_sim/research/experiment.py) valida a configuração e resolve o padrão legado. [checkpoint.py](../../src/vs_sim/research/checkpoint.py) grava o metadado e centraliza a restauração nativa.
- [train.py](../../src/vs_sim/research/train.py) e [parallel_bench.py](../../src/vs_sim/research/parallel_bench.py) compartilham a construção da política. [test_rl_training.py](../../tests/test_rl_training.py) cobre dimensões configuráveis, ativação, inicialização, metadado, leitura legada e retomada.
- [diagnose_ppo.py](../../scripts/diagnose_ppo.py), [RL_ARCHITECTURE_DIAGNOSTICS.json](../../RL_ARCHITECTURE_DIAGNOSTICS.json) e este relatório contêm a reprodução e as medições.

## Benchmark e testes

A bancada iniciou uma MLP nova com seed de política 7123, seeds de treino 1000–1999, cenário resolvido e hiperparâmetros do run. Quatro processos `spawn` coletaram 128 passos por processo em cada um dos 32 rollouts. O minibatch foi 128 e houve quatro épocas por rollout. A bancada mede aprendizado sem avaliações periódicas ou gravação de checkpoints. A máquina usa Windows e Ryzen 5 5600, com Python 3.12.6, PyTorch 2.7.1+cpu e SB3 2.7.1. PyTorch intraop, interop e bibliotecas numéricas ficaram em uma thread por processo. O monitor térmico padrão continuou habilitado e reportou a fonte CSV indisponível. As temperaturas da sessão ficaram sem leitura.

| Medida | Resultado |
| --- | --- |
| Parâmetros treináveis | 377.033 no ator, 376.513 no crítico, 753.546 no total |
| Transições e rollouts | 16.384 e 32 |
| Aprendizado ativo | 19,86 s, sendo 14,47 s de coleta e 5,38 s de otimização |
| Transições/s | 825,17 durante aprendizado, 647,20 com montagem e fechamento, 583,48 desde o início do comando |
| Otimização | 168 ms por rollout em média |
| Memória | Pico amostrado de 1.311,08 MiB na soma dos working sets e 1.199,15 MiB de commit privado, pai mais quatro processos |
| Tamanho histórico de `model.zip` | 9.275.751 bytes no melhor, 9.275.729 no final, incluindo Adam |

A inferência usa o melhor checkpoint, vetores reais da amostra e CPU. Cada valor resume 24 médias de 64 chamadas, após 64 chamadas de aquecimento por caminho e tamanho de batch. `predict` inclui conversão da observação e retorno da ação. O caminho de probabilidades e valor começa com tensor pronto. Os tempos estão em µs por batch.

| Inferência | Batch 1, média / mediana / P95 | Batch 4, média / mediana / P95 |
| --- | --- | --- |
| `predict` determinístico | 230,3 / 230,1 / 243,3 | 282,7 / 283,4 / 295,7 |
| Distribuição e crítico | 203,7 / 202,9 / 212,9 | 301,2 / 297,4 / 338,6 |

O smoke criou `runs/rl-architecture-smoke`, fez 512 transições e retomou por mais 512 com quatro ambientes. Os passos 0, 512 e 1.024 foram publicados com metadado `mlp`. O hash de pesos na fronteira das duas sessões coincidiu, ambas atualizaram os pesos e latest e best apontaram para o passo 1.024 ao fim.

O viewer do simulador em SDL dummy carregou LATEST no passo 6.999.040, BEST no 6.085.120, HISTORICAL no 5.999.104 e retornou a LATEST, sempre iniciando em tempo zero com a seed 2001. O histórico do run tinha 53 entradas. A CLI de avaliação de desenvolvimento reproduziu tempo, retorno, XP e contagens de ações por seed do manifesto do melhor checkpoint. O retorno médio foi 513,528 e a sobrevida média foi 55,28 s nas cinco seeds. Os hashes históricos foram conferidos novamente após essas verificações.

A suíte completa com Python 3.12.6 teve **537 aprovados e uma falha**, antes e depois. `test_full_horizon_profiles_differ_only_in_xp_reward` espera coeficiente de XP 0,50 no arquivo `config/rl_ppo_315s_xp050.json`. A alteração local preexistente usa 10,0 e foi preservada. O teste expandido de treino compara dimensões, `Tanh`, inicialização ortogonal, metadado, pesos e estados do Adam ao ler o formato legado. Os demais testes relevantes passaram, incluindo troca de taxa na retomada, transferência do ator com reinício de crítico e Adam, acompanhamento, histórico, interrupção térmica e coleta em subprocessos. Também conferi a conservação de linhas completas nas permutações e das máscaras nas edições de campos. [Teste do perfil](../../tests/test_rl_experiment.py#L68) · [Teste de treino e retomada](../../tests/test_rl_training.py#L32)

## Próxima implementação

Começaria com dois extratores de mesma forma de saída e instâncias independentes, um para o ator e outro para o crítico. O ponto de integração é uma nova opção do seletor com `features_extractor_class`, `features_extractor_kwargs` contendo a especificação do encoder e `share_features_extractor=False`. O SB3 cria instâncias distintas do extrator. Para redes de ramos com formas diferentes, a seleção também aceita uma classe `ActorCriticPolicy` própria. A etapa de recompensa precisará transferir também o extrator do ator dessa nova opção. Os caminhos de avaliação, viewer, subprocessos e retomada regular consomem o modelo pela interface existente.

| Grupo | Dimensões iniciais por ramo | Agregação |
| --- | --- | --- |
| Comuns e prioritários | `53 → 16 → 16` por linha, pesos compartilhados dentro de cada lista | Média e máximo mascarados, contagem normalizada e menor distância válida em cada lista. A saída é 34 por lista. Usar sentinela `−1` para a menor distância indisponível. |
| Gemas | `7 → 8 → 8` por linha | Média e máximo mascarados e contagem, saída 17. |
| Regiões | `91 → 12 → 8` por região | Concatenar os 32 índices em ordem, saída 256. Preservar zeros válidos nas linhas ausentes. |
| Global, arma e geometria, passivos | `127 → 32`, `48 → 16`, `10 → 8` | Projeções dos grupos em ordem fixa. |
| Fusão | `397 → 64 → 64` | Cabeças de nove logits e um valor nos ramos respectivos. |

Manter os canais de validade por campo e usar presença no pooling de entidades para excluir padding antes da redução. Para conjuntos vazios, usar embeddings agregados zerados com contagem zero. A menor distância explícita dá ao crítico acesso ao sinal que hoje parece concentrado nos primeiros slots. Compararia esse mínimo com uma média ponderada por uma função fixa de distância como ablação, se o primeiro conjunto de resultados justificar a comparação. Validade de entrada, permutações de linhas completas, conjuntos vazios, truncamento e duas instâncias de pesos são casos de regressão específicos para a próxima arquitetura.

Com `common_limit=32`, a proposta tem aproximadamente 77 mil parâmetros e 0,26 milhão de multiplicações e acumulações por observação somando os ramos, frente a 754 mil parâmetros e 0,75 milhão na MLP. A estimativa conta camadas lineares com todos os slots, sem custos de máscaras, agregação, conversão e despacho de kernels. Para `common_limit=128` a estimativa linear sobe para 0,47 milhão. O custo de operações pequenas na CPU exige repetir batch 1, batch 4 e 16.384 transições com quatro ambientes. A comparação de aprendizado deve controlar orçamento, PPO, cenário e seeds e tratar a arquitetura como a variável experimental.

As principais incertezas são a cobertura tardia, os prioritários com mais de uma entidade, a contribuição da gema extra, a transferência para a disponibilidade de campos do JEV e o custo real do pooling em CPU. As observações da amostra são correlacionadas dentro de episódios. As métricas descrevem a amostra e um sorteio de permutação por observação, sem intervalos de confiança. As trajetórias alternativas ampliam a cobertura e podem alimentar a rede com estados raros no run. Os parâmetros de largura e agregação são escolhas iniciais para validação nas seeds de desenvolvimento.

## Reprodução

Na raiz do projeto, use a `.venv` existente e diretórios novos para gravação. A captura e a comparação em uma mesma revisão reproduzem os diagnósticos. Para reproduzir o teste de regressão histórico, execute a captura com `src` da revisão anterior em `PYTHONPATH` e restaure o caminho antes da comparação. O exemplo extrai somente `src` para uma pasta independente.

```powershell
$py = '.\.venv\Scripts\python.exe'
$run = 'runs/rl-315s-xp1000-lr0001'
$work = 'reports/rl-architecture-repro'
$old = '320aa70be03b6f7b4b0f706ee398860843d88304'
New-Item -ItemType Directory -Path $work -ErrorAction Stop | Out-Null
git archive --format=zip --output="$work/old.zip" $old src
Expand-Archive -LiteralPath "$work/old.zip" -DestinationPath "$work/old"
$savedPythonPath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = (Resolve-Path "$work/old/src").Path
    & $py -B scripts/diagnose_ppo.py --run $run --revision $old --capture "$work/before.npz"
} finally {
    $env:PYTHONPATH = $savedPythonPath
}
```

Exporte a configuração resolvida do manifesto para que a bancada use a recompensa, a taxa e os demais hiperparâmetros históricos.

```powershell
@'
import json
from pathlib import Path
import sys

manifest = json.loads(Path(sys.argv[1]).read_bytes())
for key in ("scenario", "experiment"):
    with (Path(sys.argv[2]) / f"{key}.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest[key], stream, ensure_ascii=False, indent=2)
'@ | & $py - "$run/checkpoints/step-06085120/manifest.json" $work

& $py -B -m vs_sim.research.parallel_bench --config "$work/scenario.json" --experiment "$work/experiment.json" `
    --n-envs 4 --transitions 16384 --rollout-transitions 512 --batch-size 128 --max-wall-seconds 60 `
    --output "$work/parallel.json"
& $py -B scripts/diagnose_ppo.py --run $run --reference "$work/before.npz" `
    --parallel-benchmark "$work/parallel.json" --output "$work/results.json"
```
