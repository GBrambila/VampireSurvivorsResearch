# PPO V4 — janela de aprendizado seletivo

O braço de cabeça fixa produziu atualizações menores da política e melhorou a cauda inferior estocástica frente ao controle. No determinístico, sua cauda piorou. A diferença de sobrevivência média entre os braços foi pequena frente à variação entre seeds. O controle melhorou a sobrevivência determinística em relação à origem neste painel, de modo que esta repetição do orçamento não reproduziu a regressão histórica.

## Protocolo

Os dois braços partem de `g5-obstacles-v4-7m/checkpoints/step-15368704`. Cada braço reinicia os episódios nos cursores publicados de seus oito ambientes e executa **41 rollouts, 83.968 transições novas**. O passo final `15452672` aparece em diretórios independentes dos checkpoints históricos. No controle A, o PPO atualiza todos os parâmetros. B fixa `mlp_extractor.policy_net` e `action_net`. Os extratores do ator e todo o crítico continuam treináveis.

Os braços compartilham pesos, Adam, seeds, cenário Fidelity V2, encoder V4, horizonte de 487 s e Domain Randomization do arquivo de origem. O rollout agrega 2.048 decisões em oito ambientes, com batch 256, quatro épocas, LR constante de `0,000025`, gamma `0,9998`, GAE `0,95`, entropia `0,01` e clipping global em `0,5`. A recompensa de treino mantém `0,1` por segundo, `0,2` por XP, potencial de HP e penalidade de morte zero. Os checkpoints são publicados no início, após 8, 16, 24, 32 e 40 rollouts e no fim. A avaliação ocorre depois dos dois treinos.

O experimento usa a coleta, o buffer, o loop de otimização e a publicação existentes. Os hooks medem cada minibatch e verificam os tensores fixos após cada passo do Adam. Em B, `requires_grad=False` faz o gradiente ficar `None`, de modo que os parâmetros continuam nos grupos de Adam e o otimizador pula suas atualizações. Isso também muda a composição da norma global que determina o clipping e, portanto, pode mudar a escala dos gradientes do extrator e do crítico.

O painel de avaliação foi fixado em **42001–42020** antes dos treinos, fora das partições do checkpoint e dos diagnósticos arquivados consultados. Cada seed usa a mesma física nominal e o mesmo gerador de amostragem de ações nos três modelos. A avaliação mantém a fórmula independente anterior (`0,1` por segundo, `0,1` por XP, `−2` na morte e o potencial de HP). O IC95% da diferença média usa 10.000 reamostragens dos pares por seed, separadas por modo. Bloqueios totais e parciais são medidos em ticks físicos. As taxas por comando usam somente comandos de movimento, e as taxas por minuto usam o tempo ativo. [Plano e hashes](selective-learning-20261203/plan.json) · [Método anterior](CONFIRMATION_AND_CRITIC.md)

## Atualizações e integridade

A e B completaram **1.312 passos do Adam em 164 épocas** cada. O primeiro rollout foi idêntico bit a bit nos oito tensores verificados, inclusive vantagens e retornos. Ele também coincidiu com a coleta do piloto de equivalência para a mesma origem. As trajetórias divergem após a primeira atualização, com 47.007 transições variadas em A e 47.695 em B, sob as mesmas regras de reset e sorteio. [Hashes do rollout A](selective-learning-20261203/A/first-rollout.json) · [Hashes do rollout B](selective-learning-20261203/B/first-rollout.json) · [Captura de referência](update-equivalence-validated-20261203/step-15368704/collection.json)

| Mediana | A | B |
| --- | ---: | ---: |
| Norma global antes → depois do clipping | 8,8955 → 0,5000 | 7,3409 → 0,5000 |
| Norma do ator antes → depois | 0,7259 → 0,0406 | 0,3308 → 0,0229 |
| Norma do crítico antes → depois | 8,8676 → 0,4983 | 7,3301 → 0,4995 |
| Fator de clipping | 0,0562 | 0,0681 |
| KL aproximado por rollout | 0,001758 | 0,000229 |
| Entropia por rollout, nats | 1,2811 | 1,2539 |

O clipping atuou em 1.312 minibatches de A e 1.305 de B. No primeiro minibatch pareado, as normas pré-clipping do extrator do ator (0,1778) e do crítico (0,2820) eram iguais. Com a cabeça fora do gradiente, a norma global passou de 0,6550 em A para 0,3333 em B. O fator foi 0,7633 em A e 1,0000 em B. Após esse primeiro passo, as distribuições de estados e os gradientes também podem divergir. O KL da tabela é a métrica do SB3 em relação à política que coletou cada rollout. [Minibatches de A](selective-learning-20261203/A/updates.jsonl) · [Minibatches de B](selective-learning-20261203/B/updates.jsonl)

| Componente | A, Δ L2 (% do inicial) | B, Δ L2 (% do inicial) |
| --- | ---: | ---: |
| Extrator do ator | 0,19981 (0,728%) | 0,21907 (0,799%) |
| `mlp_extractor.policy_net` | 0,43463 (1,622%) | 0 (0%) |
| `action_net` | 0,05565 (2,176%) | 0 (0%) |
| Extrator do crítico | 0,22996 (0,827%) | 0,24655 (0,887%) |
| `mlp_extractor.value_net` | 0,51895 (1,829%) | 0,51201 (1,805%) |
| `value_net` | 0,01221 (0,263%) | 0,00793 (0,171%) |

Em B, pesos, momentos e contadores das duas camadas fixas permaneceram idênticos em todos os passos observados. A cabeça ficou em **283.728** passos do Adam, enquanto extratores e crítico chegaram a **285.040**, assim como todos os grupos em A. O carregamento normal para inferência preservou os estados do otimizador e os pesos dos dois checkpoints. A cabeça fixa ainda recebe uma representação que muda com o extrator.

Em um eventual descongelamento com Adam preservado, o primeiro gradiente da cabeça avançaria seu contador para 283.729 e reutilizaria os momentos herdados. Os demais componentes avançariam para 285.041. A correção de viés já está saturada para os betas do Adam nessa escala de passos. Os momentos da cabeça permaneceram sem decaimento durante a pausa, então a resposta ao primeiro gradiente depende do alinhamento com esses momentos. O fluxo declarativo comum valida um contador uniforme. Uma continuação de B exigiria tratamento explícito dos contadores por parâmetro. [Relatório de A](selective-learning-20261203/A/training.json) · [Relatório de B](selective-learning-20261203/B/training.json)

Os tempos medidos de treino foram **285,62 s em A** e **275,35 s em B**, com pico de 70,8 °C durante essa fase. Os arquivos originais registraram coleta e otimização acumuladas com a origem. Subtraindo 17.290,91 s de coleta e 6.228,28 s de otimização herdadas, os tempos desta execução foram 203,89 s e 81,13 s em A, e 192,12 s e 82,61 s em B. O runner passou a zerar os dois cronômetros ao carregar a origem. Os modelos e resultados da execução original foram preservados. [Verificação dos 14 checkpoints, hashes e tempos corrigidos](selective-learning-20261203/training-verification.json)

## Avaliação independente

Vinte episódios por política e modo, 120 no total. A coleta durou **694,72 s** com seis processos, sob o lock compartilhado e a proteção térmica estrita. O pico da sessão foi de **78,0 °C**, com temperatura inicial de 48,9 °C e média de 71,56 °C. Todos os episódios terminaram em morte antes do horizonte de 487 s.

| Modo | Política | Retorno mín / médio / máx | Sobrevivência média | Mediana | P10 | Mínimo | XP médio | XP/min | Abates médios |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Determinístico | Origem | 6,02 / 39,44 / 70,75 | 211,55 s | 213,95 s | 75,19 s | 49,82 s | 210,40 | 55,80 | 261,20 |
| Determinístico | A | 20,81 / 45,21 / 85,30 | 257,64 s | 249,86 s | 177,75 s | 135,02 s | 222,65 | 49,82 | 302,15 |
| Determinístico | B | 4,40 / 47,15 / 67,21 | 254,29 s | 300,82 s | 144,16 s | 51,70 s | 245,50 | 54,50 | 308,45 |
| Estocástico | Origem | 16,07 / 41,57 / 69,65 | 230,46 s | 250,90 s | 124,38 s | 111,17 s | 212,95 | 53,51 | 268,15 |
| Estocástico | A | 8,89 / 46,81 / 79,57 | 260,07 s | 286,80 s | 138,06 s | 56,60 s | 236,25 | 53,99 | 315,20 |
| Estocástico | B | 21,12 / 49,59 / 85,56 | 265,56 s | 282,87 s | 172,95 s | 137,17 s | 258,55 | 56,70 | 322,40 |

| Modo | Contraste | Δ sobrevivência média, s [IC95%] | Δ retorno médio [IC95%] | Δ XP médio [IC95%] |
| --- | --- | ---: | ---: | ---: |
| Determinístico | B − A | −3,35 [−61,64 a +48,69] | +1,93 [−11,24 a +13,93] | +22,85 [−52,60 a +92,75] |
| Determinístico | A − origem | +46,09 [+7,32 a +85,28] | +5,77 [−2,51 a +14,06] | +12,25 [−33,90 a +56,85] |
| Determinístico | B − origem | +42,74 [−16,88 a +100,11] | +7,71 [−6,25 a +21,03] | +35,10 [−47,15 a +112,55] |
| Estocástico | B − A | +5,49 [−27,46 a +39,31] | +2,77 [−3,94 a +9,78] | +22,30 [−21,00 a +67,30] |
| Estocástico | A − origem | +29,61 [−12,60 a +72,62] | +5,24 [−4,01 a +14,52] | +23,30 [−29,80 a +77,15] |
| Estocástico | B − origem | +35,09 [+4,67 a +64,67] | +8,01 [+0,28 a +15,39] | +45,60 [−2,90 a +92,90] |

| Modo | Política | Mortes antes de 60 / 90 / 120 / 180 s | Ticks de bloqueio total / parcial | Ticks total / parcial por 100 movimentos | Decisões bloqueadas por 100 movimentos |
| --- | --- | ---: | ---: | ---: | ---: |
| Determinístico | Origem | 2 / 3 / 3 / 9 | 6.728 / 3.991 | 17,12 / 8,70 | 6,66 |
| Determinístico | A | 0 / 0 / 0 / 3 | 4.693 / 2.888 | 6,92 / 4,08 | 2,87 |
| Determinístico | B | 1 / 2 / 2 / 5 | 4.948 / 3.054 | 12,17 / 7,48 | 5,04 |
| Estocástico | Origem | 0 / 0 / 1 / 4 | 2.541 / 2.791 | 4,73 / 4,69 | 2,46 |
| Estocástico | A | 1 / 1 / 1 / 6 | 3.398 / 3.524 | 7,88 / 6,90 | 3,87 |
| Estocástico | B | 0 / 0 / 0 / 3 | 2.080 / 2.677 | 2,93 / 3,71 | 1,76 |

As taxas da tabela são médias das taxas por episódio. No estocástico, B reduziu **2,11 decisões bloqueadas por 100 comandos** em relação a A (IC95% −4,69 a −0,24). Essa diferença foi de +2,18 no determinístico (IC95% −0,64 a +5,79). A diferença média B − A em XP/min foi de +4,69 no determinístico (IC95% −2,90 a +12,01) e +2,71 no estocástico (IC95% −3,05 a +9,95). O JSON inclui os pares, percentis restantes, taxas por minuto, abates, mortes precoces e exposição por onda. [Resumo e diferenças pareadas](selective-learning-20261203/evaluation/results.json) · [Resultados por partida](selective-learning-20261203/evaluation/episodes.json)

B elevou o P10 estocástico em 34,89 s frente a A (IC95% −31,01 a +110,50) e passou de uma morte antes de 120 s para zero. O P10 determinístico caiu 33,59 s (IC95% −149,22 a +45,69) e B teve duas mortes antes de 120 s, frente a zero em A. A redução mais clara no modo estocástico foi a de bloqueios por comando. Os ICs B − A incluem zero para retorno médio, sobrevivência média, XP e abates nos dois modos. O congelamento e sua interação com o clipping formam uma única intervenção. Os novos rollouts partiram dos cursores publicados, pois os rollouts históricos estavam indisponíveis. Cada braço teve uma única execução. Os ICs descrevem a incerteza entre seeds de avaliação para esses checkpoints, e a variação entre treinos permanece em aberto. [Diferenças de P10 e mediana com bootstrap pareado](selective-learning-20261203/evaluation/survival-quantiles.json)

## Validação

A suíte integral passou com **816 aprovados e 3 pulados** em 193,96 s. A rodada final dos **16 testes dirigidos** passou em 9,24 s. Ela cobre a equivalência do controle com `TimedPPO`, a integridade do Adam e dos pesos fixos após carregar, o avanço do extrator e do crítico, a rejeição de um primeiro rollout divergente, os cronômetros e o cálculo das diferenças pareadas. Os hashes da origem foram conferidos antes e depois. A avaliação utilizou exclusivamente as seeds previstas, preservando 3001–3010.

## Artefatos

- [Manifesto final de A](selective-learning-20261203/A/checkpoints/step-15452672/manifest.json) · [Manifesto final de B](selective-learning-20261203/B/checkpoints/step-15452672/manifest.json)
- [Estado e hashes das fontes](selective-learning-20261203/results.json). SHA-256 do resumo de avaliação `0293d5355fe952f3fba712780d31a680d000f5fda40fd3683d22fa5d25c090ea`.

## Reprodução

No worktree `runs/.worktrees/ppo-experiments-v1`, use um diretório novo e o registro HWiNFO ativo. O comando utiliza o lock compartilhado e o lock da run de origem. Os braços treinam em sequência. A parada térmica preserva o último checkpoint publicado e interrompe a sequência. Se apenas a avaliação for interrompida, repita o comando com o mesmo diretório, acrescentando `--evaluate-only`. Ele verifica os dois checkpoints finais e reaproveita os episódios publicados. A retomada de treino parcial fica fora do protocolo de comparação.

```powershell
Set-Location 'C:\Projetos\VampireSurvivorsResearch\vs-simulator\runs\.worktrees\ppo-experiments-v1'
$env:PYTHONPATH = "$((Get-Location).Path)\src;$((Get-Location).Path)"
$destino = "reports/ppo-policy-diagnostics/selective-learning-$([guid]::NewGuid().ToString('N').Substring(0,8))"
& '../../../.venv/Scripts/python.exe' -B -X utf8 -m scripts.run_ppo_selective_experiment `
  --project ../../.. --require-thermal --jobs 6 --output $destino
```
