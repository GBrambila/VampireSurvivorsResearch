# Parte 5.1A — Viabilidade preliminar de uma política hierárquica

**Vale testar a complementaridade entre as políticas congeladas.** O simulador permite fazer esse teste sem treinar especialistas. A adoção de uma hierarquia depende de mostrar que políticas diferentes vencem em contextos reconhecíveis pela V4 e que a troca preserva esses ganhos.

## Evidências e candidatos

A Parte 1 confirmou a equivalência das atualizações com o SB3 e demonstrou acoplamento do ator e do crítico pelo clipping global. A confirmação comportamental deu pouco apoio à adoção do clipping independente. Na Parte 2, o sinal defensivo permaneceu recuperável após o pooling. Na Parte 3, ganhos e perdas variaram entre competências e streams nos braços de exposição tardia e retenção por KL. Na Parte 4, F2 melhorou frente a A2-41 em HP120 e P10 nos dois modos. Os IC95% de HP120 cruzaram zero e a massa de ações dominadas no teste subiu 0,85 pp. O experimento de preferência ficou aquém dos critérios congelados. A hipótese de que três políticas reduzam interferência entre objetivos permanece em aberto. [Equivalência](../../reports/ppo-policy-diagnostics/UPDATE_EQUIVALENCE.md) · [Representação V4](../../reports/ppo-policy-diagnostics/DECODING_V4.md) · [Síntese](../../reports/ppo-policy-diagnostics/PPO_RESEARCH_SYNTHESIS_V4.md) · [Retenção comum](../../reports/ppo-policy-diagnostics/retention-analysis-v4/painel-comum.md) · [Parte 4](../../runs/ppo-experiments/v4-counterfactual-preference-41/evaluation/REPORT.md)

Os números abaixo vêm do painel principal `2101–2120`, no cenário Fidelity V2 nominal de 487 s, com a mesma recompensa de avaliação e inícios em 0 s. Cada célula apresenta os modos **determinístico / estocástico**. A origem é a mesma nos dois resumos e foi listada uma vez.

| Checkpoint | Sobrevivência média, s | P10, s | HP120 incondicional | XP/min | Abates/min |
| --- | ---: | ---: | ---: | ---: | ---: |
| Origem `15368704` | 255,2 / 263,5 | 91,3 / 130,9 | 69,2 / 64,3 | 63,4 / 61,9 | 71,1 / 74,8 |
| D1-128 `15630848` | 280,3 / 309,8 | 203,6 / 290,5 | 95,1 / 86,1 | 59,4 / 56,0 | 65,5 / 65,7 |
| D1-256 `15892992` | 272,4 / 268,7 | 168,4 / 153,4 | 99,0 / 98,4 | 55,9 / 55,9 | 74,7 / 77,2 |
| C2-256 `15892992` | 238,4 / 286,4 | 162,5 / 169,0 | 76,6 / 91,6 | 44,2 / 48,7 | 62,0 / 65,0 |
| F2-41 `15452672` | 277,5 / 283,3 | 127,0 / 182,3 | 84,5 / 92,4 | 58,1 / 54,7 | 67,1 / 70,0 |

- **Defesa.** D1-128 é o candidato inicial pelo P10 e por zero mortes antes de 120 s nos dois modos. D1-256 teve mais HP120 e mais abates/min, com cauda inferior pior. C2-256 chegou a 315 s em 11/20 partidas estocásticas, frente a 6/20 de D1-128, com menor XP/min. Serve como contraste de competência tardia.
- **Farm.** A origem lidera XP/min, e D1-256 lidera abates/min. F2-41 combina sobrevivência média relativamente alta com XP/min próximo ao de D1-128. Serve como candidato de equilíbrio, com melhora frente ao próprio controle, sem evidência de domínio sobre os demais nessas métricas.

O ranking de partidas completas mistura oportunidades encontradas com qualidade da resposta. Escolher um especialista exige comparar o que cada política faz quando recebe o mesmo estado. [Consolidação até E](../../reports/ppo-policy-diagnostics/retention-analysis-v4/results.json) · [Consolidação F](../../runs/ppo-experiments/v4-counterfactual-preference-41/evaluation/summary.json)

## Restauração e comparação local

**Viável.** A bancada anterior reproduziu 32 estados e suas trajetórias até 1, 3 e 10 s, incluindo hashes físicos, RNGs, ações e métricas. `clone_episode` copia o `Episode`, com observador e adaptador ligados à cópia. `verify_restore` reexecuta a política de origem e confere as testemunhas. O banco do currículo também fornece episódios serializados e verificados por hash, com RNGs, relógio, progressão e multiplicadores de DR. Os tensores V4 arquivados, por si só, são insuficientes para restaurar a física. Para estados anteriores a 120 s, o caminho é reapresentar as ações dos replays arquivados. [Piloto comportamental](../../reports/ppo-policy-diagnostics/BEHAVIORAL_PILOT.md#b-ação-inicial-e-política-de-continuação) · [Replay e medição](../../scripts/ppo_behavior_replay.py) · [Banco do currículo](../03-progressive-learning/CURRICULUM_V4.md)

O piloto anterior forçava uma ação inicial e comparava continuações. Para medir competência, a política testada deve escolher **desde a primeira ação** e permanecer ativa durante toda a janela. A mesma cópia de partida fornece HP, XP, cooldowns e RNGs iniciais. No estocástico, parear também a seed de ação por repetição. Ações diferentes podem mudar os estados e o consumo posterior do RNG físico. Os marcos usam o relógio físico, com morte registrada e término por horizonte tratado como censura. [Implementação de `rollout_window`](../../scripts/ppo_behavior_replay.py)

## Menor piloto proposto

1. **Fixar 24 estados antes de medir resultados.** Usar oito de cada faixa `[0,120)`, `[120,300)` e `≥300 s`, com uma condição por trajetória e seed. Reusar replays para o início e o banco de treino para as demais faixas. Separar 12 seeds para escolha exploratória e 12 para verificação. Em cada metade, selecionar quatro estados de perigo, quatro de oportunidade de XP/combate e quatro de conflito entre ambos por critérios baseados na V4. Balancear nominal/DR onde houver cobertura. Preservar os sufixos reservados e as seeds finais. Fixar cenário, hashes e tensor inicial e excluir estados sem dez segundos até o horizonte.
2. **Rodar 120 janelas determinísticas** de até 10 s, cinco políticas por estado. Ler 1 e 3 s na mesma trajetória. Medir HP perdido, mortes, bloqueios por comando de movimento, XP e abates incrementais e retorno comum. O marco principal é 10 s. Reportar cobertura e contrastes por estado, com reamostragem por seed de origem. O orçamento é de aproximadamente 18 mil decisões nominais, mais replays e verificações. À taxa histórica de 432 decisões/s com quatro processos, as janelas por si só equivalem a cerca de 42 s. Clonagem, ondas densas e restauração aumentam o tempo de parede. [Taxa histórica](../../reports/ppo-policy-diagnostics/BEHAVIORAL_PILOT.md#c-protocolo-de-calibração-do-crítico)
3. **Verificar inversão de vantagem.** Na primeira metade, selecionar o par candidato e a melhor política fixa pelo retorno comum. Na segunda, exigir que a política de defesa reduza dano em pelo menos três de quatro estados de perigo frente à de farm, sem mortes extras. Exigir que a de farm obtenha mais XP em pelo menos três de quatro oportunidades, sem perdas médias de HP ou mortes extras. Uma regra congelada que escolha a política pelo contexto observável deve melhorar o retorno comum frente à referência fixa, com guardas de dano, mortes e XP. Um oráculo retrospectivo pode quantificar o teto da seleção. Se uma política fixa já cobrir ambos os contextos, ou a vantagem aparecer só no ajuste, encerrar a hipótese com esse conjunto. Cobertura insuficiente deixa o teste inconclusivo. Com sinal favorável, confirmar o par em duas repetições estocásticas por estado de verificação e verificar as duas direções de troca em janelas curtas antes de treinar o seletor.

## Desenho posterior, se o piloto justificar

| Política | Treinamento proposto |
| --- | --- |
| Farm | PPO V4 independente, inicializado a partir do candidato que converte oportunidades em XP. Priorizar XP e progressão com guardas de HP e mortes. Usar abates como métrica para conferir se o incentivo gera progressão. |
| Defesa | PPO V4 independente, inicializado a partir do melhor candidato em perigo. Priorizar sobrevivência e preservação de HP, com guarda de coleta e abates. Avaliar a capacidade de recuperar espaço e voltar a produzir XP. |
| IA principal | Congelar os dois especialistas e aprender uma escolha binária com o objetivo global comum. Começar com fronteiras de cerca de 3 s e descontar as recompensas pela duração efetiva da opção. Ajustar a cadência somente se os resultados a 1, 3 e 10 s justificarem. |

As três políticas podem consumir a V4 atual. O especialista ativo produz as nove ações usuais a 15 Hz, mantendo física, ataques e progressão durante a alternância. A cadência proposta requer cerca de um forward do seletor por 45 forwards do especialista, cerca de 2,2% a mais em forwards se tiverem a mesma rede. O tempo total precisa de medição. Treinar dois atores e críticos independentes soma os orçamentos de coleta, e o seletor recebe menos decisões por segundo simulado. Generalização exige testar estados alcançados pelos dois especialistas, física nominal e DR, seeds disjuntas e eventual transferência com o mesmo contrato observável.

Os principais riscos são uma entrada difícil deixada pelo outro especialista, alternância que interrompe ataque ou coleta, reação tardia sob compromisso temporal e um seletor que converge para um único especialista. Recompensas locais podem favorecer fuga prolongada ou farm que consome HP. A V4 continua parcialmente observável, e um ganho local de 10 s pode custar progressão futura. Começar com especialistas congelados isola o valor da seleção e evita deslocar simultaneamente a distribuição dos três aprendizes.
