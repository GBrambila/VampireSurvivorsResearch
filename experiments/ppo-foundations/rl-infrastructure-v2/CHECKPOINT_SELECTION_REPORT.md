# Seleção de checkpoint e validação da física corrigida

**F-best, aos 2.789.888 passos, é a origem recomendada para os dois braços.** Na física corrigida com encoder v3, foi superior a E-latest em sobrevida média, P10, HP aos 60 s, XP e retorno médio nos dois modos. A evidência abrange 20 seeds pareadas e uma execução de aprendizagem por braço. Ela sustenta a escolha de pesos para transferência dentro deste projeto.

| Física e encoder | Política | Modo | Sobrevida média | P10 | XP médio | HP médio aos 60 s |
|---|---|---|---:|---:|---:|---:|
| Histórica v2 | E-latest | Determinístico | 208,96 s | 127,82 s | 223,45 | 77,6 |
| Histórica v2 | F-best | Determinístico | 246,19 s | 135,02 s | 249,10 | 77,8 |
| Histórica v2 | F-latest | Determinístico | 175,91 s | 120,69 s | 181,40 | 64,2 |
| Histórica v2 | E-latest | Estocástico | 179,34 s | 108,40 s | 185,90 | 69,2 |
| Histórica v2 | F-best | Estocástico | 204,97 s | 127,98 s | 181,60 | 76,4 |
| Histórica v2 | F-latest | Estocástico | 147,40 s | 77,55 s | 142,00 | 57,0 |
| Corrigida v2 | E-latest | Determinístico | 192,69 s | 126,02 s | 214,50 | 80,6 |
| Corrigida v2 | F-best | Determinístico | 215,63 s | 138,46 s | 219,85 | 87,0 |
| Corrigida v2 | E-latest | Estocástico | 185,19 s | 104,95 s | 204,00 | 77,4 |
| Corrigida v2 | F-best | Estocástico | 230,58 s | 133,10 s | 213,15 | 80,8 |
| Corrigida v3 | E-latest | Determinístico | 165,83 s | 108,45 s | 190,75 | 78,6 |
| Corrigida v3 | F-best | Determinístico | 210,49 s | 139,23 s | 210,45 | 87,2 |
| Corrigida v3 | E-latest | Estocástico | 166,33 s | 89,16 s | 173,05 | 75,4 |
| Corrigida v3 | F-best | Estocástico | 202,89 s | 133,37 s | 180,45 | 80,4 |

A vantagem pareada de F-best sobre E-latest na condição v3 foi de **44,66 s** no determinístico, com intervalo bootstrap de 95% [15,26, 74,79], e **36,56 s** no estocástico, intervalo [−1,11, 74,28]. O retorno médio de F-best foi 124,27 e 108,71. Os retornos de E-latest foram 109,96 e 101,16. F-best também apresentou menor dano imediatamente evitável por minuto de exposição à segunda onda no recorte amostrado. Na v3, sua incidência estimada foi 15,40 e 15,31 HP/min, ante 43,26 e 35,99 no E. Os contrafactuais de dano são amostras dos contatos e testam quatro ticks. A maioria dos contatos amostrados continuou oferecendo ao menos uma ação sem dano.

## Efeito da física e da percepção

Para F-best, a troca exclusivamente de física mudou a média em −30,56 s no determinístico e +25,61 s no estocástico. Sobre a mesma física corrigida, a troca para v3 mudou em −5,14 s e −27,69 s. Para E-latest, os respectivos contrastes foram −16,28 s e +5,85 s na física, depois −26,85 s e −18,86 s na observação. Os intervalos bootstrap dos oito efeitos incluem zero. A semântica nova está fora da distribuição em que esses checkpoints foram treinados. O desempenho congelado fornece referência para medir adaptação posterior.

A execução de desenvolvimento sempre usa a configuração média calibrada de velocidade e raio. Na coleta de aprendizagem, ambos os novos braços conservam o DR de F com 50% de episódios originais e multiplicadores independentes uniformes de 0,80 a 1,20 nos demais. Isso mantém a distribuição de variação do checkpoint escolhido enquanto a física de contato e a semântica do encoder são corrigidas. Os resultados do piloto E × F-latest e a seleção de F-best são comparações diferentes. Os pesos de F-best têm orçamento próprio de 2.789.888, e os de E-latest e F-latest têm 2.999.808. O efeito causal de DR e seu desempenho sob perturbações na física corrigida continuam inconclusivos.

## Contrato e rastreabilidade

Contact Fidelity V1 separa o centro do corpo da posição mundial. Antonio usa raio físico de 0,09 u e offset aproximadamente (−0,010, +0,070) u no referencial do JEV. Somente os tipos com amostras têm offsets calibrados. O contato registra a interseção aceita antes do afastamento. A trava compartilhada de recebimento de dano continua independente da invulnerabilidade. Oito passos de 60 Hz reproduzem os intervalos observados na captura de referência, sob as condições registradas. As flores do cerco nascem com HP igual a três vezes o nível corrente. Ataques e coleta mantêm os referenciais já validados. DR escala raio e offsets juntos. [Calibração de origem](../../calibration/rl-contact-fidelity-v1/REPORT.md)

Em v3, a folga assinada e a aproximação radial usam os centros defensivos conhecidos. As 6.200 entradas, layout, ações e arquitetura neural permanecem iguais. Campos desconhecidos mantêm máscaras e o contrato legado do JEV permanece disponível. A publicação v3 registra `sim_defensive_observation.v1` no manifesto. Com os checkpoints históricos, a avaliação da percepção v3 usou `--allow-defensive-transfer` explicitamente e não gravou pesos. O treino v3 exige perfil corrigido. A leitura convencional continua validando a especificação e rejeita divergências mesmo com shapes iguais.

Foram reaproveitados os episódios arquivados de E-latest e F-latest no cenário histórico, após verificar hashes, seeds, configurações e versões. Foram executados 200 episódios novos. A execução v2 corrigida de F-best terminou seus quatro lotes antes de um erro de agregação. Os lotes foram preservados, verificados por seed, modo e configuração e completados com E-latest, sem repetir F-best. O v3 foi executado integralmente. O painel 2101–2120 é independente do treino e já foi consultado. As seeds 3001–3010 ficaram reservadas. [Dados e contrastes pareados](../../../reports/rl-infrastructure-v2/checkpoint-selection.json) · [Integridade dos pesos e Adam](../../../reports/rl-infrastructure-v2/checkpoint-integrity.json)

## Reprodução

Use as variáveis de [operação](TRAINING_PLAN.md). Informe um destino novo para cada avaliação. O painel longitudinal de estabilidade usa os mesmos arquivos congelados de representação.

```powershell
$e = Join-Path $fresh 'E-v2g-xp050-gamma999/checkpoints/step-02999808'
$fBest = Join-Path $fresh 'F-v2g-dr-v1/checkpoints/step-02789888'
$pilot = Join-Path $project 'reports/rl-domain-randomization-v1/generalization-3m-pilot'
$diagnostics = 'reports/rl-infrastructure-v2'
$common = @('--control', $e, '--randomized', $fBest, '--root', $fresh, '--condition', 'original', '--jobs', '4', '--selected-checkpoints', '--skip-panel', '--require-thermal', '--hwinfo-csv', $csv)
& $py -B -m scripts.evaluate_domain_randomization @common --reuse-pilot $pilot --output "$diagnostics/selection-original"
& $py -B -m scripts.evaluate_domain_randomization @common --contact-mode corrected-legacy --output "$diagnostics/selection-corrected-legacy"
& $py -B -m scripts.evaluate_domain_randomization @common --contact-mode corrected-defensive --allow-defensive-transfer --output "$diagnostics/selection-corrected-defensive"
& $py -B -m scripts.summarize_contact_comparison --results $diagnostics --pilot $pilot --output "$diagnostics/checkpoint-selection.json"
```
