# Diagnóstico integrado do braço E e da partida humana

**E é o controle indicado para F.** No mesmo orçamento de 2.999.808 transições, E chegou mais longe, preservou mais HP e coletou mais XP total que C e D nas 20 seeds independentes. A duração aumentou mais que o ritmo de coleta. O ganho inclui progressão e abates, com menos exposição imediata a ameaças. A recuperação de ações seguras ao perturbar raio ou velocidade continua sem confirmação. F pode ser iniciado manualmente como comparação **dentro do cenário congelado**, com E como controle de treino do zero. Para interpretar F como evidência de transferência ao jogo, priorize a verificação de contatos e o cerco dos 300 s. [Comparação pareada](comparison.json) · [Auditoria de fidelidade](FIDELITY_REPORT.md).

A gravação humana terminou aos **456,07 s**, no nível 12, com **712 XP acumulados** e primeiro dano aos **70,53 s**. Houve retornos confirmados aos mesmos IDs de gemas na janela de 5:00–5:20. Nos 13 episódios espaciais com redução líquida da densidade e inimigos identificados se deslocando no rumo do afastamento, a primeira coleta ocorreu uma mediana de **16,78 s** depois de sair. As gemas continuaram representadas regionalmente durante o afastamento. A perda de pins individuais e a mistura por setor são limitações concretas da localização no tensor. [Partida humana](human-summary.json) · [Manobras](kiting-maneuvers.json) · [Auditoria da percepção](xp-observation-audit.json).

## Braço E

O monitor registrou `completed` e `transition_budget`. A sessão saiu do zero, usou oito ambientes, PPO com gamma 0,999, GAE 0,95, XP 0,50 e arquitetura V2-G. Levou 9.708,39 s de treino e 3.792,83 s de otimização dentro desse total. A taxa foi 308,99 transições/s. A explained variance de 0,931 e a KL de 0,00137 são do último registro de treinamento. A série por atualização é indisponível. As 85 avaliações de desenvolvimento são determinísticas, nas seeds 2001–2005. [Configuração efetiva, checkpoint e curva completa](arm-e-summary.json).

| Transições | Sobrevivência média (s) | XP médio | HP médio aos 60 s¹ |
|---:|---:|---:|---:|
| 0 | 9,36 | 3,0 | 0,0 |
| 99.840 | 68,27 | 8,6 | 37,6 |
| 249.856 | 160,29 | 16,2 | 106,4 |
| 499.712 | 103,05 | 27,6 | 43,2 |
| 999.936 | 78,65 | 52,8 | 28,0 |
| 1.999.872 | 115,66 | 144,8 | 61,6 |
| 2.372.608, best de desenvolvimento | 213,63 | 237,0 | 94,4 |
| 2.999.808, latest | 166,32 | 162,2 | 65,6 |

¹ Mortes anteriores recebem HP zero. A bateria calcula também as médias entre sobreviventes. Entre 100k e 1M, a queda de sobrevivência a partir do pico de 250k coincidiu com aumento de XP. O best venceu o latest nas cinco seeds do monitor. A ordem das médias inverteu no painel independente. [Curvas de A–E](figuras/01-curvas-aprendizado.png).

### Inferência independente

Cada linha tem 20 episódios nas seeds 2101–2120. As execuções estocásticas usaram um gerador de ações com a seed do episódio. Peso, Adam, encoder e cenário vieram dos checkpoints. O mesmo gerador dá pareamento no início da partida. Decisões e níveis diferentes podem mudar o consumo posterior de RNG da física. As estimativas de incerteza reamostram seeds, com um único treino por braço. Os passos de retomada de C e os marcos best diferentes constam nos manifests. A comparação fatorial usa exclusivamente os *latest* de orçamento igual. [Avaliações e hashes](comparison.json).

| Checkpoint | Modo | Média / mediana / P10 (s) | XP médio | XP/min¹ | HP aos 60 s² | Abates médios |
|---|---|---:|---:|---:|---:|---:|
| A best | Det. | 91,21 / 94,02 / 57,01 | 111,10 | 72,24 | 43,8 | 122,30 |
| A latest | Det. | 70,62 / 66,88 / 40,35 | 82,40 | 70,18 | 17,6 | 89,25 |
| B best | Det. | 70,59 / 74,58 / 55,37 | 91,00 | 76,67 | 28,6 | 101,50 |
| B latest | Det. | 70,41 / 69,57 / 56,69 | 89,20 | 75,54 | 23,2 | 98,00 |
| C best | Det. | 99,27 / 98,31 / 60,00 | 118,45 | 70,60 | 36,0 | 140,60 |
| C latest | Det. | 98,15 / 108,62 / 49,54 | 127,60 | 76,51 | 40,8 | 147,65 |
| D best | Det. | 100,60 / 99,63 / 64,19 | 111,25 | 65,38 | 49,8 | 140,20 |
| D latest | Det. | 84,10 / 85,90 / 63,34 | 95,05 | 66,94 | 42,0 | 110,00 |
| **E best** | Det. | **187,75 / 164,07 / 127,45** | 194,15 | 61,96 | **82,6** | 264,60 |
| **E latest** | Det. | **208,96 / 214,42 / 127,82** | **223,45** | 65,43 | 77,6 | **281,45** |
| A best / latest | Est. | 64,00 / 66,44 / 47,43 · 55,32 / 52,97 / 39,74 | 75,00 / 67,10 | 70,52 / 72,18 | 20,8 / 8,0 | 84,95 / 74,75 |
| B best / latest | Est. | 55,60 / 52,15 / 41,62 · 58,10 / 52,83 / 45,14 | 67,25 / 71,95 | 72,14 / 73,11 | 10,4 / 8,8 | 74,50 / 80,15 |
| C best / latest | Est. | 77,35 / 60,29 / 40,23 · 76,31 / 75,41 / 38,13 | 86,55 / 92,50 | 69,28 / 70,90 | 19,8 / 23,0 | 105,05 / 107,40 |
| D best / latest | Est. | 87,30 / 86,77 / 46,60 · 77,76 / 76,40 / 46,41 | 85,50 / 80,10 | 59,29 / 62,85 | 34,2 / 19,6 | 103,00 / 94,10 |
| **E best** | Est. | **164,15 / 139,55 / 113,14** | 163,95 | 61,25 | **69,6** | 214,10 |
| **E latest** | Est. | **179,34 / 139,86 / 108,40** | **185,90** | 61,25 | 69,2 | **258,40** |

¹ Média das razões por episódio. ² Média incondicional. No latest determinístico de E, mínimo/P05 foram 81,78/122,54 s. No estocástico foram 83,30/102,19 s. No best esses pares foram 123,58/125,39 s e 68,18/81,78 s. E chegou aos 60 s em 20/20 nos quatro grupos. O latest alcançou 120 s em 19/20 det. e 16/20 est. e 300 s em 3/20 e 2/20. Uma partida estocástica atingiu 315 s. [Caudas, HP aos 15/30/45/60/90/120 s e chegadas](comparison.json).

| Contraste de orçamento igual | Sobrevivência, det. (s) | Sobrevivência, est. (s) | ΔXP det. / est. |
|---|---:|---:|---:|
| E − C, gamma com XP 0,5 | +110,81 [78,38 a 142,81] | +103,03 [65,27 a 141,85] | +95,85 / +93,40 |
| E − D, redução de XP com gamma 0,999 | +124,86 [94,01 a 156,56] | +101,57 [65,17 a 139,77] | +128,40 / +105,80 |
| E − C − D + B, interação | +97,12 [65,42 a 130,45] | +83,36 [40,91 a 127,89] | +90,00 / +85,25 |
| E latest − E best, checkpoints distintos | +21,22 [−30,71 a 69,18] | +15,19 [−26,77 a 56,79] | +29,30 / +21,95 |

Os intervalos bootstrap de 95% descrevem a variação entre seeds de diagnóstico. A interação sugere que gamma alto e XP menor funcionaram melhor juntos nesta bateria. Falta replicação com outras inicializações ou trajetórias de treino para quantificar a estabilidade desse efeito. O latest é a referência de orçamento para F. O best continua útil para acompanhar a cauda determinística. [Contrastes por HP, abates e onda](comparison.json).

### Defesa e progressão

- **A progressão ganhou tempo.** E-latest terminou em nível médio 7,05 / 6,50 e 281,45 / 258,40 abates nos dois modos. C-latest terminou em 5,50 / 4,55 e D-latest em 4,80 / 4,45. E coletou menos XP/min que C, com 58,70 / 58,25 na primeira onda e 55,67 / 52,75 na segunda por exposição agregada. O dano por emissão, agregado no episódio, foi 0,610 / 0,617, acima de C, 0,527 / 0,527, e D, 0,484 / 0,432. A fração de emissões que atingiu um inimigo foi 47% em E e 54–57% em C. A composição e o HP das ondas posteriores também afetam o dano por emissão. O deslocamento líquido sobre a distância percorrida ficou em 0,19 / 0,17 e nenhuma direção passou de 24% das decisões de E-latest. Há trechos de afastamento, combate e coleta. [Eficiência por onda, distribuição de ações e exposição](comparison.json).
- **E reduz exposição e ainda erra contatos.** Na primeira e segunda ondas, E-latest perdeu 42,4 e 22,1 HP/min em modo determinístico, contra 82,6 e 47,5 de C e 80,3 e 97,5 de D. No estocástico, E perdeu 50,8 e 32,6. Esteve a até 0,15 u de folga, aproximadamente, em 10,7% e 4,3% do tempo determinístico da primeira e segunda ondas. Todos os contrafactuais foram verificados com a ação original e RNG pareado. Entre 70 estados de dano selecionados para E-latest, 69 admitiram saída sem dano em quatro ticks, 51 em 0,4 s e 44 em 1,35 s. Em 65/70 existia alternativa imediata que preservava XP, nível, abates e dano causado na janela. A amostra seleciona uma decisão danosa por episódio e onda quando disponível. As frações descrevem os estados selecionados, não o conjunto de decisões da política. [Janelas, massa segura e comparações com C/D](comparison.json).
- **O painel indica ganho de segurança, com adaptação geométrica ainda inconclusiva.** Aos 3M, a massa segura em estados mistos foi 78,24% para E, 73,72% para C e 74,36% para D nos 4.096 estados. Nas 557 variantes físicas, a massa em estados mistos foi cerca de 82,0% / 70,6% / 67,3%. A ablação dos oito canais de geometria em E mudou 130/4.096 argmax, TV média de 2,25%, e alterou a massa segura mista de 78,24% para 78,19%. O RMS dos pesos geométricos de ator/crítico foi 0,17902/0,17496 em 1M e 0,18554/0,17898 em 3M. Nos casos em que uma mudança física tornou perigosa a escolha originalmente segura, E recuperou 0/7 em cada marco de 1M, 2M e 3M, com denominadores pequenos. A distribuição de ações mudou, mas isso ainda dá pouca evidência de adaptação defensiva de argmax aos novos corpos. [Ablação, pesos e recuperação por condição e onda](geometry-panel.json).

## Benchmark humano

Sessão `20261129-232911-15700c47fdee44539c15ac853ace40e0-r000001`, JEV 0.18.3. O fechamento registrou fila drenada. As contagens dos rodapés conferiram com 27.960 frames de input, 4.259 snapshots de entidades, 16.446 registros de eventos e 18.003 registros ordenados de armas. As filas com indicadores de descarte ficaram em zero. A série `game-state.v3` tem 3.560 linhas de estado v4 e difere da Observação v2 de IA. Os saltos de contador nessa série não permitem inferir perda de pacotes. As reversões de ticks em eventos e armas são de callbacks aninhados. Os 4.259 snapshots de entidades concordaram com o input no frame e no relógio ativo. O relógio da fase terminou em 456,070574 s, o somatório dos passos de física em 456,053765 s e o tempo de parede em 470,299065 s. O hit letal ocorreu aos 454,821 s. O relógio ainda avançou até o GameOver. [Integridade e SHA-256 dos seis arquivos](human-summary.json).

O HP inicial era 120. O primeiro hit, tipo 0, reduziu 120 para 116 aos 70,534 s. Os 25 eventos de dano e os 25 de contato descrevem os mesmos impactos. O replay de HP e os eventos concordam em 120 HP perdidos no total e zero ganhos. Os 546 IDs de gemas coletadas somam 712 XP e conferem com o XP acumulado do estado final. O nível 12 começa em 605 XP, portanto o saldo no nível foi **107 de 115**, faltando 8 para o próximo. O Whip foi a única arma identificada e chegou ao nível 8 aos 206,84 s, sem evolução nem passivos equipados. Há uma escolha do item 41 em 244,19 s, sem novo equipamento. No nível 10, o multiplicador Might passou de 1,0 para 1,1. Os IDs de power-up adquiridos foram 26/24/28 no nível 10 e 21 no nível 5. A captura não nomeia esses enums nem registra um rótulo inequívoco de modo. [Atributos, loadouts, eventos e limitações](human-summary.json).

| Tempo (s) | 15 | 30 | 45 | 60 | 90 | 120 | 180 | 240 | 300 | 315 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HP | 120 | 120 | 120 | 120 | 92 | 88 | 64 | 51 | 42 | 42 |
| XP total | 3 | 12 | 20 | 31 | 49 | 118 | 184 | 314 | 415 | 512 |
| Nível | 1 | 2 | 3 | 3 | 4 | 5 | 7 | 8 | 10 | 11 |

Os comparativos diretos se limitam a 315 s. O humano teve 31 XP aos 60 s contra uma média de 58,7 no E-latest determinístico nessa onda, com menor desgaste. Aos 315 s, o humano tinha 512 XP e 42 HP. A única chegada de E teve 450 XP e 8 HP. São duas trajetórias com progressão, populações e sorteio distintos. São referências de competência e tolerância a danos, sem estimar um desempenho humano médio. [Detalhes e fatores de confusão](FIDELITY_REPORT.md).

## Afastamento, retorno e recuperação de XP

As oportunidades são IDs estacionários amostrados dentro da câmera e a até 0,80 u. O detector exige o mesmo ID permanecer disponível, afastamento de pelo menos 1,60 u por pelo menos 2 s, reentrada a 0,80 u e evento de coleta em até 2 s. Agrupa gemas próximas com janelas coincidentes. Os resultados usam amostragem de 4 Hz e censuram lacunas. A dissipação recebe confirmação de deslocamento quando pelo menos um inimigo inicial é identificado vivo fora do disco de 1,25 u no retorno, deslocado em pelo menos 0,35 u no rumo do afastamento, e a densidade líquida cai. Morte, despawn sem morte observada e identidade perdida são registrados em separado. A unidade de análise é a região de coleta. Várias regiões podem compartilhar parte de um único percurso.

**O trecho de 5:00–5:20 contém múltiplos retornos.** No primeiro exemplo, às 295,79 s as gemas 1340, 1341 e 2280 estavam perto do jogador. Ele saiu aos 296,57 s, chegou a 3,45 u da região aos 305,84 s e reentrou aos 310,35 s. Coletou os três IDs entre 311,90 e 312,89 s, recuperando 3 XP com HP constante em 42. A densidade caiu de 8 para 5. O inimigo 2233 permaneceu vivo e saiu da região, cinco inimigos iniciais foram confirmados mortos e quatro novos indivíduos entraram. Alguns corredores fecharam e outros abriram. O número de raios retos geometricamente livres passou de quatro para três, com mudança de direção livre, o que impede atribuir toda a liberação ao deslocamento. [Mapa, snapshots e curvas do caso](figuras/02-humano-no-horizonte.png).

No segundo exemplo, saiu aos 305,50 s, atingiu 3,69 u da área aos 315,32 s, retornou aos 319,09 s e recolheu IDs 2147, 2151, 2153 e 2429 entre 319,77 e 320,19 s. A primeira recompensa veio **14,27 s** após a saída, com **5 XP** recuperados e zero HP perdido. A densidade local passou de 24 para 15 e a contagem de raios livres de zero para três. O ID 2273 se deslocou para fora enquanto estava vivo. Morreram 23 inimigos iniciais. Esse retorno cruza o horizonte de 315 s e fica fora da comparação direta com as políticas, assim como as coletas posteriores nele. Os dados confirmam o retorno após cerca de 15 s e mostram contribuição mista de perseguição, abates e mudança de composição. [Mapa, ameaças e coleta](figuras/03-humano-cruza-horizonte.png).

| Recorte | Grupos / deslocamento confirmado | Grupos/min | Grupos/100 oportunidades | XP dos IDs recuperados | XP/HP nas janelas¹ | Primeiro XP, mediana (s) |
|---|---:|---:|---:|---:|---:|---:|
| Humano, 456,07 s | 46 / 13 | 6,05 | 8,23 | 119 | 1,35 | 25,70 |
| Humano, 0–315 s | 32 / 11 | 6,10 | 7,27 | 77 | 1,12 | 25,70 |
| C latest, det. / est. | 78 / 4 · 53 / 1 | 2,38 / 2,08 | 3,42 / 3,21 | 108 / 74 | 0,13 / 0,11 | 8,87 / 8,87 |
| D latest, det. / est. | 67 / 3 · 62 / 1 | 2,39 / 2,39 | 3,89 / 4,23 | 112 / 86 | 0,14 / 0,09 | 8,50 / 9,23 |
| E best, det. / est. | 117 / 3 · 90 / 5 | 1,87 / 1,64 | 3,11 / 2,99 | 203 / 155 | 0,26 / 0,18 | 14,10 / 10,03 |
| E latest, det. / est. | 99 / 7 · 88 / 4 | 1,42 / 1,47 | 2,36 / 2,45 | 145 / 153 | 0,19 / 0,21 | 10,67 / 10,10 |

¹ HP desduplicado pela união das janelas do mesmo episódio. As janelas têm também coleta nova, abates e dano de outras fontes. O numerador usa exclusivamente o XP recuperado daqueles IDs antigos. No recorte humano comum, 23/32 grupos perderam a câmera inteiramente pelo menos uma vez. Em E-latest, foram 28/99 em det. e 14/88 em est. As políticas conseguem voltar e matar inimigos durante a sequência. E melhora a eficiência dessas janelas em relação a C e D, mas retorna com menor frequência por oportunidade observada. Os resultados não medem se valia a pena voltar em cada situação. Reconstrução de D pelo replay das ações arquivadas e de C por reinferência, ambos com hash terminal igual ao original. [Dados por região e seed](kiting-maneuvers.json) · [Exemplos das três políticas](figuras/04-retornos-agentes.png).

### Escala temporal

Nas 13 manobras humanas com deslocamento confirmado, a distribuição foi a seguinte. A liberação indica a primeira amostra com redução da contagem e pelo menos um seguidor identificado fora da região. O retorno começa na máxima separação.

| Intervalo | Mediana (s) | Q1–Q3 (s) | Extremos (s) |
|---|---:|---:|---:|
| Saída até máxima separação | 10,25 | 7,95–13,83 | 6,57–19,57 |
| Saída até liberação observada | 6,73 | 4,72–7,93 | 3,52–13,97 |
| Máxima separação até reentrada | 6,93 | 4,55–8,48 | 3,77–12,25 |
| Fora da região | 15,78 | 13,78–23,25 | 12,50–28,03 |
| Saída até primeiro XP | 16,78 | 15,30–24,12 | 13,78–28,93 |
| Sem pin individual de nenhum alvo | 10,52 | 5,65–12,18 | 0–14,43 |
| Fora da câmera | 1,20 | 0–3,00 | 0–18,00 |

A mediana de 16,78 s representa 252 decisões nominais de 15 Hz. O peso de uma recompensa isolada fica em **0,283** com gamma 0,995 e **0,777** com gamma 0,999. Aos 15 s, os pesos são 0,324 e 0,798. As meias-vidas do desconto são 9,22 e 46,19 s. O núcleo local da GAE a lambda 0,95 é cerca de 1,22 s e 1,31 s em soma de pesos, e o roll-out por ambiente mede 64 decisões ou ~4,27 s. A propagação através da estimativa do crítico pode carregar efeitos posteriores. Esses números distinguem atraso, desconto e estimação. A duração do percurso não determina o quanto da trajetória precisou ser antecipado. [Distribuições, conversões e dados amostrados](kiting-maneuvers.json).

## O que a V2-G preserva sobre as gemas

A V2-G tem 6.200 valores de entrada. A origem do vetor espacial é o jogador. Os 32 setores usam oito direções de 45° em quatro anéis. De perto, os cortes medianos reconstruídos são 0,638 e 1,322 u. O detalhe vai até o canto mais distante da câmera, mediana 4,660 u nesta captura. O anel exterior é ilimitado. Os 24 pins mais próximos e uma possível gema de maior valor dentro do detalhe carregam X/Y e XP, sem ID. Cada setor contém contagem, quantidade de valores válidos, mínimo, máximo, soma e média do XP. Os campos globais distinguem ausência, cobertura e truncamento por quantidade. Os embeddings de pins de gemas passam por média/máximo mascarados, enquanto os 32 embeddings regionais mantêm sua ordem. O tensor também omite a posição absoluta do jogador. [Campos, offsets, máscaras e normalização](xp-observation-audit.json).

A normalização de contagem é (n/(n+16)) e a soma (xp/(xp+40)). Nos 4.515 setores exteriores ocupados analisados, as medianas foram 14 gemas e 17 XP, escaladas a 0,467 e 0,298. Os máximos foram 114 e 185, escalados a 0,877 e 0,822. Nenhum atingiu 0,9. A perda dominante encontrada é de resolução, não saturação. O setor dá rumo aproximado, mas vários centros de massa podem produzir os mesmos valores. Em três casos reais de afastamento, mover retrospectivamente a gema 332 entre 2,85 e 3,41 u ao longo do mesmo setor distante preservou o vetor projetado exatamente. É um testemunho de ambiguidade de distância, mantendo os demais dados fixos, e não um par de partidas naturalmente idênticas. [Testemunhos de alias e distribuição](xp-observation-audit.json).

Nos retornos de 5:00–5:20, a concentração permaneceu dentro do raio de detalhe. Os IDs alvo ficaram sem nenhum pin em 7,50 s no primeiro exemplo e 10,52 s no segundo, essencialmente pelo limite e pela competição com gemas mais próximas. O censo regional os representou durante toda a saída, misturados a outros XP. Em manobras mais longas, as concentrações permaneceram exclusivamente no anel distante por até 58,50 s. O rumo e a mudança de setor podem sustentar retorno quando o setor é dominante. Quando há concentrações concorrentes, a observação instantânea admite trajetórias e distâncias de retorno diferentes. A seleção de comuns é limitada a 32 mais 16 prioridades. Os resumos regionais preservam densidade e velocidade de grupos, com perda da identidade e das trajetórias de seguidores além dos pins. A reconstrução usa arquivos detalhados offline. A sessão carece do fluxo V2 publicado para verificação de perdas, máscaras e ordem exata de entrega. Nenhum ID oculto foi enviado a uma política.

**Ordem de experimentação para XP.** Primeiro compare a política sem memória em situações de setor dominante e setores compartilhados, e meça se os resumos atuais sustentam o retorno. Se a falha acompanhar a confusão radial, avalie uma representação agregada um pouco mais fina, por exemplo um centro de massa ou uma divisão do anel distante compatível com JEV. Se a informação desaparecer ao mudar de setor ou entrar num conjunto misto, uma memória espacial causal de concentrações, atualizada com posição observável e censura de coletas, resolve um problema mais delimitado que GRU/LSTM. Recorrência passa a ser uma hipótese para dependências que persistam após essas comparações, como manter associada a ameaça que cruzou setores. A gravação confirma ambiguidade e ausência de pins, e mostra que toda a sequência frequentemente conserva informação direcional.

## Próximos experimentos

1. **Mantenha E como controle de F, com XP 0,5 e gamma 0,999.** Preserve o cenário, a inicialização e as seeds de treino. Compare física nominal e variações reservadas no mesmo orçamento. A prioridade é massa segura em casos mistos, recuperação de segurança por raio/velocidade e manutenção de XP e HP no cenário nominal. A bateria de E já fornece controle. [Protocolo de F](../../experiments/ppo-foundations/rl-domain-randomization-v1/REPORT.md).
2. **Verifique contato e cerco em isolamento antes de atribuir transferência.** A posição usada pela V2-G pode se desviar do centro físico em escala relevante para uma decisão. O cerco observado aos 300 s tem 30 HP e o cenário usa 42. Separe o diagnóstico dessas correções e, se alterar o cenário futuramente, estabeleça outra referência para comparações. [Fidelidade e ordem proposta](FIDELITY_REPORT.md).
3. **Meça competências nos 315 s.** Na abertura, acompanhe o HP aos 30 e 60 s, mortes precoces e o XP no mesmo tempo. Até 120 s, compare dano evitável por minuto e eficiência ofensiva. Depois, use retorno aos mesmos IDs após perder os pins, conservação de HP e abates por oportunidade, com resultados dos setores dominantes e mistos separados. Avalie o cerco dentro da janela final sem esperar que o agente complete retornos cujo XP só chega depois de 315 s. Reserve as seeds 3001–3010.

A referência humana é uma única trajetória. A maior eficiência de retorno pode depender de onde nasceu o XP, da densidade nativa e da precisão manual. Os padrões de ida e volta permitem formular uma hipótese de coordenação temporal, com pouca base para inferir intenção ou antecipação explícita.

## Reprodução e validação

Na raiz do simulador, use um diretório novo para preservar as saídas antigas.

```powershell
$py = '.\.venv\Scripts\python.exe'
$out = 'reports/rl-human-benchmark-and-arm-e-repeat'
& $py -B -m scripts.diagnose_human_benchmark --output $out
& $py -B -m scripts.diagnose_arm_e --output $out --jobs 4
& $py -B -m scripts.diagnose_arm_e --output $out --panel-only
& $py -B -m scripts.diagnose_arm_e --output $out --coverage-replay
& $py -B -m scripts.summarize_human_benchmark --output $out
& $py -B -m scripts.plot_human_benchmark --output $out
& $py -B -m pytest -o addopts='' -p no:cacheprovider -q tests/test_human_benchmark_diagnostics.py
```

Tempo de parede de 11,08 s para o humano e calibração, incluindo leitura incremental de 385,6 MB. A etapa de inferência e replay de 160 episódios levou 572,78 s em quatro processos. O painel geométrico levou 15,93 s e a cobertura natural adicional levou 31,31 s. O CSV térmico estava desatualizado e o monitor emitiu o aviso previsto. A geração processa um snapshot por vez, com recortes compactos de posição e IDs. Os lotes por seed ficam em `policy-episodes/`. A regressão dirigida antes das mudanças teve 79 aprovações. A conferência final teve 84 aprovações em 7,63 s, incluindo cinco testes novos, e verificou 121 hashes. A suíte completa registrou 638 aprovações em 87,66 s e a falha preexistente do perfil local `rl_ppo_315s_xp050.json`, cujo `raw_xp` é 10,0 em vez de 0,50. A configuração efetiva de E veio dos manifests de E, com 0,50. Pesos e Adam foram verificados antes e depois da inferência. Os relatórios estruturados enumeram os hashes das gravações, checkpoints e painéis usados. [Integridade da bateria](policy-stage.json) · [Comparação e fontes](comparison.json).
